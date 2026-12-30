# Copyright 2026 The RLinf Authors.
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
"""Vectorized one-step replay and fresh-world checkpoint resume."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .learning import Learner, Recipe

CPU = torch.device("cpu")


class Session:
    """Train in a synchronous Hopper environment owned by the caller."""

    def __init__(
        self, c: Recipe, env, resume: str | None = None, *, device: torch.device = CPU
    ):
        self.c, self.env = c, env
        low, high = map(torch.as_tensor, (env.action_space.low, env.action_space.high))
        self.device = device
        self.agent = Learner(c, env.obs_dim, low.to(device), high.to(device))
        self.steps = 0
        self.replay = [
            torch.zeros(c.capacity * c.worlds, *shape, device=device)
            for shape in [(env.obs_dim,), low.shape, (), (), (env.obs_dim,)]
        ]
        if resume is not None:
            self.restore(torch.load(resume, map_location="cpu", weights_only=True))
        self.obs = env.reset()[0]["states"].clone()
        self._states(self.obs)

    def _states(self, x):
        if (
            x.shape != (self.c.worlds, self.env.obs_dim)
            or x.dtype != torch.float32
            or x.device != self.device
        ):
            raise ValueError(
                f"Expected finite float32 Hopper states [worlds, obs_dim] on {self.device}, got {x.shape} {x.dtype} on {x.device}"
            )

        self._finite(x)

    @staticmethod
    def _finite(x):
        if x.is_cuda:
            torch._assert_async(x.isfinite().all(), "Nonfinite rollout tensor")
        elif not x.isfinite().all():
            raise ValueError("Nonfinite rollout tensor")

    def step(self) -> dict:
        """Bootstrap timeouts on final observations, never on reset states."""
        c = self.c
        with torch.no_grad():
            action, _ = self.agent.sample(self.obs)
            self._finite(action)
            obs, r, term, timeout, info = self.env.step(action)
            next_obs = obs["states"].clone()
            self._states(next_obs)
            if (
                any(v.shape != (c.worlds,) for v in (r, term, timeout))
                or term.dtype != torch.bool
                or timeout.dtype != torch.bool
                or any(v.device != self.device for v in (r, term, timeout))
            ):
                raise ValueError(
                    f"Expected rewards and boolean flags per world on {self.device}, got {[(t.shape, t.dtype, t.device) for t in (r, term, timeout)]}"
                )
            self._finite(r)
            y = next_obs
            done = term | timeout
            mask = info.get("_final_observation")
            if mask is None:
                mask = torch.zeros_like(done)
            if (
                not isinstance(mask, torch.Tensor)
                or mask.shape != done.shape
                or mask.dtype != torch.bool
            ):
                raise ValueError(
                    f"Expected boolean final observation mask {done.shape}, got {getattr(mask, 'shape', None)} {getattr(mask, 'dtype', None)}"
                )
            if done.is_cuda:
                torch._assert_async(
                    (mask.to(self.device) == done).all(),
                    "Invalid final observation mask",
                )
            elif not torch.equal(mask, done):
                raise ValueError("Missing or inconsistent final observation mask")
            if "final_observation" in info:
                self._states(info["final_observation"]["states"])
                y = torch.where(
                    done[:, None], info["final_observation"]["states"], next_obs
                )
            elif done.is_cuda:
                torch._assert_async((~done).all(), "Missing final observation")
            elif done.any():
                raise ValueError("Missing final observation")
            offset = (self.steps % c.capacity) * c.worlds
            for buf, x in zip(
                self.replay, (self.obs, action, r, c.gamma * (~term), y), strict=True
            ):
                buf[offset : offset + c.worlds].copy_(x)
            self.steps += 1
            self.obs = next_obs
        result = {
            "reward": r.sum() if r.is_cuda else r.sum().item(),
            "timeouts": timeout.sum() if timeout.is_cuda else int(timeout.sum()),
            "terminations": term.sum() if term.is_cuda else int(term.sum()),
        }
        size = min(self.steps, c.capacity) * c.worlds
        if size >= max(c.warmup, c.batch):
            indices = torch.randint(
                size, (c.batch,), generator=self.agent.rng, device=self.device
            )
            result.update(self.agent.update([buf[indices] for buf in self.replay]))
        return result

    def _components(self, agent: Learner | None = None) -> dict:
        a = agent or self.agent
        return {
            "actor": a.actor,
            "critics": a.q,
            "target": a.target,
            "temperature": a.temperature,
            "policy_optimizer": a.policy,
            "critic_optimizer": a.critic,
            "temperature_optimizer": a.tuner,
        }

    def save(self, path: Path) -> None:
        """Replace the previous file only after serialization succeeds."""
        state = {
            "format": "fastsac-v1",
            "backend": self.device.type,
            "training": asdict(self.c),
            "steps": self.steps,
            "updates": self.agent.updates,
            "components": {k: v.state_dict() for k, v in self._components().items()},
            "replay": self.replay,
            "generator": self.agent.rng.get_state(),
            "reset_rng": self.env._np_generator.bit_generator.state,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            tmp = Path(file.name)
            try:
                torch.save(state, file)
                file.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)

    def restore(self, state: dict) -> None:
        """Restore the learner and replay before sampling a fresh reset."""
        if state.get("format") != "fastsac-v1" or state.get("training") != asdict(
            self.c
        ):
            raise ValueError(
                "Incompatible FastSAC checkpoint or training configuration"
            )
        if state.get("backend", "cpu") != self.device.type:
            raise ValueError(
                f"Incompatible checkpoint backend {state.get('backend')!r}, expected {self.device.type}"
            )
        steps = state["steps"]
        first = (max(self.c.batch, self.c.warmup) + self.c.worlds - 1) // self.c.worlds
        if (
            type(steps) is not int
            or steps < 0
            or state["updates"] != max(0, steps - first + 1)
        ):
            raise ValueError(
                f"Inconsistent checkpoint counters {steps=}, updates={state['updates']}"
            )
        # Stage a fresh learner and RNG so a malformed late field cannot
        # leave the live policy paired with a partially restored replay.
        buffers = state["replay"]
        if len(buffers) != len(self.replay):
            raise ValueError(
                f"Expected {len(self.replay)} replay buffers, got {len(buffers)}"
            )
        for dest, src in zip(self.replay, buffers, strict=True):
            if (
                not isinstance(src, torch.Tensor)
                or src.shape != dest.shape
                or src.dtype != dest.dtype
                or not src.isfinite().all()
            ):
                raise ValueError(
                    f"Invalid checkpoint replay: expected finite {dest.shape} {dest.dtype}, got {getattr(src, 'shape', None)} {getattr(src, 'dtype', None)}"
                )
        bounds = self.env.action_space
        agent = Learner(
            self.c,
            self.env.obs_dim,
            torch.as_tensor(bounds.low, device=self.device),
            torch.as_tensor(bounds.high, device=self.device),
        )
        for key, component in self._components(agent).items():
            data = state["components"][key]
            if key == "temperature" and set(data) == {"log_alpha"}:
                data = {"base_alpha": data["log_alpha"]}
            component.load_state_dict(data)
        agent.updates = state["updates"]
        agent.rng.set_state(state["generator"])
        reset_rng = deepcopy(self.env._np_generator)
        reset_rng.bit_generator.state = state["reset_rng"]
        replay = [buf.to(self.device, copy=True) for buf in buffers]
        self.env._np_generator.bit_generator.state = reset_rng.bit_generator.state
        self.agent, self.replay, self.steps = agent, replay, steps
