# Copyright 2027 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Opt-in single-device integration checks with real RLinf workers.

Set CUBLAS_WORKSPACE_CONFIG=:4096:8 and save_interval equal to max_steps. The learner
checks the next optimizer step twice at the final checkpoint, outside training.
"""

from copy import deepcopy
from pathlib import Path

import hydra
import torch
import torch.multiprocessing as mp
from flashsac.policy import FlashSACPolicy
from flashsac.worker import FlashSACFSDPPolicy
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker
from train_flashsac import run


def _snapshot(cfg):
    return Path(cfg.runner.logger.log_path) / "published_actor.pt"


def _compare(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


class CheckedLearner(FlashSACFSDPPolicy):
    async def sync_model_to_rollout(self, publication_version):
        state = self.get_rollout_state_dict()
        actor = {k: v.cpu() for k, v in state.items() if k.startswith("actor_net.")}
        assert any("running_mean" in key for key in actor)
        assert any("running_var" in key for key in actor)
        torch.save((self.total_env_steps, actor), _snapshot(self.cfg))
        await super().sync_model_to_rollout(publication_version)

    def _training_state(self):
        components = (
            self.model,
            self.target_model,
            self.entropy_temp,
            self.normalizer,
            self.optimizer,
            self.qf_optimizer,
            self.alpha_optimizer,
            self.lr_scheduler,
            self.qf_lr_scheduler,
            self.alpha_lr_scheduler,
            self.grad_scaler,
        )
        return (
            self.update_step,
            self.total_env_steps,
            self.update_budget,
            [deepcopy(obj.state_dict()) for obj in components],
            torch.get_rng_state(),
            self.torch_platform.get_rng_state(self.device),
        )

    def save_checkpoint(self, save_base_path, step):
        super().save_checkpoint(save_base_path, step)
        if step != self.cfg.runner.max_steps:
            return
        assert self.update_step > 0
        batch = self.replay_buffer.sample(self.cfg.actor.global_batch_size)
        # C51 can add several probabilities to one bin. Fix the reduction
        # order for this probe, without changing the training execution mode.
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            before = self._training_state()
            self._update_batch(batch)
            expected = self._training_state()
            self._restore(save_base_path, restart_simulator=False)
            _compare(self._training_state(), before)
            self._update_batch(batch)
            _compare(self._training_state(), expected)
            self.logger.info(
                f"Verified exact checkpoint continuation at update {self.update_step}"
            )
            self._restore(save_base_path, restart_simulator=False)
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

    def load_checkpoint(self, load_base_path):
        super().load_checkpoint(load_base_path)
        assert not self.normalizer.returns.any()
        assert self.normalizer.rms.count.item() == self.total_env_steps
        assert self.qf_lr_scheduler.last_epoch == self.update_step
        assert self.lr_scheduler.last_epoch == self.alpha_lr_scheduler.last_epoch
        assert self.total_env_steps >= self.cfg.actor.model.warmup_transitions


class CheckedRollout(MultiStepRolloutWorker):
    async def sync_model_from_actor(self):
        version = await super().sync_model_from_actor()
        assert isinstance(self.hf_model, FlashSACPolicy)
        steps, expected = torch.load(
            _snapshot(self.cfg), map_location="cpu", weights_only=True
        )
        actual = {
            k: v.cpu()
            for k, v in self.hf_model.state_dict().items()
            if k.startswith("actor_net.")
        }
        _compare(actual, expected)
        assert self.hf_model.env_steps.item() == steps
        if not hasattr(self, "_train_calls"):
            assert self.hf_model.sampler is None
            self._train_calls = 0
            self._eval_calls = 0
            self._start_steps = steps
        assert (
            steps
            == self._start_steps + self._train_calls * self.cfg.env.train.total_num_envs
        )
        self.logger.info(f"Verified {len(actual)} actor tensors at {steps} transitions")
        return version

    def predict(self, env_obs, mode="train", **kwargs):
        model = self.hf_model
        steps = model.env_steps.item()
        if mode == "train":
            result = super().predict(env_obs, mode=mode, **kwargs)
            self._train_calls += 1
            assert model.env_steps.item() == steps + env_obs["states"].shape[0]
            if steps < model.warmup_transitions:
                assert model.sampler.cur_count.item() == 0
            else:
                assert model.sampler.cur_count.item() > 0
            return result

        sampler = model.sampler
        noise = (
            () if sampler is None else (sampler.noise, sampler.cur_n, sampler.cur_count)
        )
        saved = tuple(t.clone() for t in noise)
        actions, result = super().predict(env_obs, mode=mode, **kwargs)
        with torch.no_grad():
            mean, _ = model.actor_net.get_mean_and_std(
                model._states(env_obs), training=False
            )
        _compare(actions, mean.tanh().unsqueeze(1))
        _compare(noise, saved)
        assert model.env_steps.item() == steps
        self._eval_calls += 1
        if self._eval_calls % self.cfg.env.eval.max_steps_per_rollout_epoch == 0:
            self.logger.info(
                f"Verified {self._eval_calls} deterministic evaluation actions per env"
            )
        return actions, result

    def _predict_bootstrap(self, *args, **kwargs):
        raise AssertionError("Unexpected terminal inference")

    def _publish_env_part(self, env_part, policy_obs, *args, **kwargs):
        if env_part.transition.truncations.any():
            assert env_part.next_obs is not None and not env_part.requires_inference
            assert "states" in env_part.next_obs
            self.logger.info(
                "Verified truncation observation without terminal inference"
            )
        return super()._publish_env_part(env_part, policy_obs, *args, **kwargs)


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="maniskill_flashsac"
)
def main(cfg):
    run(cfg, actor_cls=CheckedLearner, rollout_cls=CheckedRollout)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
