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

"""Threshold semantics, per-slot frame history and backend wiring, VLM forward stubbed."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from topreward.reward_model import TOPRewardModel

CHUNK = 4
WINDOW = 8
NUM_ENVS = 3
IMAGE = (3, 8, 8)
HALF_LOGP = float(np.log(0.5))


class _StubbedScorer(TOPRewardModel):
    """Scripted scores, recording the window each call was given."""

    def __init__(self, logps, threshold=HALF_LOGP, window_frames=WINDOW):
        torch.nn.Module.__init__(self)
        self.chunk = CHUNK
        self.threshold = float(np.exp(threshold))
        self.window_frames = window_frames
        self.fps = 2.0
        self._history = {}
        self._logps = list(logps)
        self.calls = []

    def _score(self, frames_chw, instruction):
        self.calls.append((frames_chw.copy(), instruction))
        return self._logps.pop(0)


def _obs(value: float) -> torch.Tensor:
    return torch.full((NUM_ENVS * CHUNK, *IMAGE), value)


def _instructions() -> list[str]:
    return [f"task-{env}" for env in range(NUM_ENVS) for _ in range(CHUNK)]


def test_the_label_is_the_thresholded_probability():
    scorer = _StubbedScorer([np.log(0.9), np.log(0.5), np.log(0.1)])

    rewards = scorer.predict_rew(_obs(0.0), _instructions())

    assert rewards.shape == (NUM_ENVS * CHUNK,)
    # The middle env sits exactly on the threshold, which counts as success.
    assert rewards.reshape(NUM_ENVS, CHUNK)[:, 0].tolist() == [1.0, 1.0, 0.0]
    for env in range(NUM_ENVS):
        assert rewards.reshape(NUM_ENVS, CHUNK)[env].unique().numel() == 1


def test_each_env_is_scored_against_its_own_instruction():
    scorer = _StubbedScorer([np.log(0.9)] * NUM_ENVS)

    scorer.predict_rew(_obs(0.0), _instructions())

    assert [instruction for _, instruction in scorer.calls] == [
        "task-0",
        "task-1",
        "task-2",
    ]


def test_the_window_grows_into_the_previous_chunk():
    scorer = _StubbedScorer([np.log(0.1)] * (2 * NUM_ENVS))

    scorer.predict_rew(_obs(-1.0), _instructions())
    first = [frames for frames, _ in scorer.calls[:NUM_ENVS]]
    scorer.predict_rew(_obs(1.0), _instructions())
    second = [frames for frames, _ in scorer.calls[NUM_ENVS:]]

    assert all(len(frames) == CHUNK for frames in first)
    assert all(len(frames) == WINDOW for frames in second)
    # -1.0 and 1.0 land on 0 and 255, so the window runs oldest to newest.
    assert second[0][0].max() == 0
    assert second[0][-1].max() == 255


def test_a_window_longer_than_two_chunks_fills_up_over_calls():
    scorer = _StubbedScorer([np.log(0.1)] * (3 * NUM_ENVS), window_frames=3 * CHUNK)

    for _ in range(3):
        scorer.predict_rew(_obs(0.0), _instructions())

    lengths = [
        len(frames) for frames, instruction in scorer.calls if instruction == "task-0"
    ]
    assert lengths == [CHUNK, 2 * CHUNK, 3 * CHUNK]


@pytest.mark.parametrize("slots", [None, [0, 2]])
def test_reset_history_stops_a_window_spanning_episodes(slots):
    scorer = _StubbedScorer([np.log(0.1)] * (2 * NUM_ENVS))
    scorer.predict_rew(_obs(-1.0), _instructions())

    scorer.reset_history(slots)
    scorer.predict_rew(_obs(1.0), _instructions())

    lengths = [len(frames) for frames, _ in scorer.calls[NUM_ENVS:]]
    cleared = set(range(NUM_ENVS)) if slots is None else set(slots)
    assert lengths == [CHUNK if env in cleared else WINDOW for env in range(NUM_ENVS)]


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"chunk": 0}, ValueError, "chunk > 0"),
        (
            {"success_prob_threshold": float(np.log(0.46))},
            ValueError,
            "success_prob_threshold",
        ),
        ({"window_frames": 0}, ValueError, "window_frames > 0"),
        ({"fps": 0.0}, ValueError, "fps > 0"),
        ({"dtype": "bf16"}, TypeError, "torch dtype"),
    ],
)
def test_invalid_settings_are_rejected_before_loading_the_vlm(kwargs, error, message):
    settings = {"model_path": "/vlm", "chunk": CHUNK, **kwargs}
    with pytest.raises(error, match=message):
        TOPRewardModel(**settings)


@pytest.mark.parametrize(
    ("images", "instructions", "message"),
    [
        (torch.zeros(NUM_ENVS * CHUNK + 1, *IMAGE), _instructions(), "images shaped"),
        (torch.zeros(NUM_ENVS * CHUNK, 8, 8), _instructions(), "images shaped"),
        (_obs(0.0), [f"task-{env}" for env in range(NUM_ENVS)], "one per frame"),
    ],
)
def test_a_batch_that_does_not_match_the_chunk_is_rejected(
    images, instructions, message
):
    with pytest.raises(ValueError, match=message):
        _StubbedScorer([]).predict_rew(images, instructions)


class _Inputs(dict):
    def to(self, device):
        self["device"] = device
        return self


def test_score_reads_the_true_token_of_an_asserting_prompt():
    vocab, true_id, frames = 5, 3, 20
    scorer = TOPRewardModel.__new__(TOPRewardModel)
    torch.nn.Module.__init__(scorer)
    scorer.window_frames, scorer.fps, scorer.true_id = WINDOW, 2.0, true_id
    seen = {}

    def processor(**kwargs):
        seen.update(kwargs)
        return _Inputs(input_ids=torch.zeros(1, 1))

    logits = torch.arange(vocab, dtype=torch.float32)
    scorer.processor = processor
    scorer.model = lambda **inputs: types.SimpleNamespace(logits=logits.view(1, 1, -1))
    scorer.model.device = "cpu"

    clip = np.zeros((frames, 4, 6, 10), dtype=np.uint8)
    logp = scorer._score(clip, "put the bowl on the plate")

    assert logp == pytest.approx(torch.log_softmax(logits, -1)[true_id].item())
    assert seen["text"] == [
        (
            "<|vision_start|><|video_pad|><|vision_end|>The above video shows a robot "
            "manipulation trajectory that completes the following task: put the bowl "
            "on the plate Decide whether the above statement is True or not. "
            "The answer is:"
        )
    ]
    # Twenty frames are subsampled to the window; the alpha channel is dropped.
    pil = seen["videos"][0]
    assert len(pil) == WINDOW
    assert {(image.size, image.mode) for image in pil} == {((10, 6), "RGB")}
    assert seen["video_metadata"] == [
        {"fps": 2.0, "total_num_frames": WINDOW, "duration": WINDOW / 2.0}
    ]


@pytest.fixture
def backend_module(monkeypatch):
    """Import the backend with diffsynth stubbed, so no Wan install is needed."""
    pytest.importorskip("rlinf")
    for name, attrs in {
        "diffsynth": {},
        "diffsynth.models": {},
        "diffsynth.models.reward_model": {
            "ResnetRewModel": object,
            "TaskEmbedResnetRewModel": object,
        },
        "diffsynth.pipelines": {},
        "diffsynth.pipelines.wan_video_new": {
            "ModelConfig": object,
            "WanVideoPipeline": object,
        },
    }.items():
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    from topreward import backend

    return backend


def test_register_resolves_the_backend_by_name_and_is_idempotent(
    backend_module, monkeypatch
):
    import topreward
    from rlinf.envs.sim.world_model import registry

    monkeypatch.delitem(registry._REGISTRY, "wan_topreward", raising=False)
    topreward.register()
    topreward.register()

    assert registry.get_backend("wan_topreward") is backend_module.WanTopRewardBackend


def test_the_reward_model_is_built_from_the_env_config(backend_module, monkeypatch):
    built = {}
    monkeypatch.setattr(
        backend_module, "TOPRewardModel", lambda **kwargs: built.update(kwargs)
    )
    cfg = OmegaConf.create(
        {
            "chunk": 8,
            "reward_model": {
                "type": "TOPRewardModel",
                "from_pretrained": "/vlm",
                "success_prob_threshold": 0.4,
                "window_frames": 16,
                "fps": 2.0,
            },
        }
    )

    backend_module.WanTopRewardBackend.load_reward_model(cfg)

    assert built == {
        "model_path": "/vlm",
        "chunk": 8,
        "success_prob_threshold": 0.4,
        "window_frames": 16,
        "fps": 2.0,
    }


@pytest.mark.parametrize(
    ("reward_model", "message"),
    [
        ({"type": "ResnetRewModel", "from_pretrained": "/resnet_rm.pth"}, "type"),
        ({"type": "TOPRewardModel"}, "from_pretrained"),
    ],
)
def test_a_reward_model_config_for_another_scorer_is_rejected(
    backend_module, reward_model, message
):
    cfg = OmegaConf.create({"chunk": 8, "reward_model": reward_model})

    with pytest.raises(ValueError, match=message):
        backend_module.WanTopRewardBackend.load_reward_model(cfg)


@pytest.mark.parametrize("suite", ["spatial", "object"])
def test_the_shipped_config_composes_on_the_rlinf_wan_recipe(
    backend_module, monkeypatch, suite
):
    import rlinf
    from hydra import compose, initialize_config_dir

    embodied = Path(rlinf.__file__).resolve().parents[1] / "examples" / "embodiment"
    monkeypatch.setenv("EMBODIED_PATH", str(embodied))
    configs = Path(__file__).resolve().parents[1] / "configs"
    experiment = f"wan_libero_{suite}_topreward_grpo_openvlaoft"
    # The overrides of the README's launch command.
    with initialize_config_dir(config_dir=str(embodied / "config"), version_base="1.1"):
        cfg = compose(
            config_name=f"wan_libero_{suite}_grpo_openvlaoft",
            overrides=[
                f"hydra.searchpath=[file://{configs}]",
                "+reward_model@env.train.reward_model=topreward",
                "env.train.backend=wan_topreward",
                f"runner.logger.experiment_name={experiment}",
                f"actor.model.model_path=/sft-{suite}",
                "env.train.reward_model.from_pretrained=/vlm",
                f"env.train.wan_wm_hf_ckpt_path=/wan-{suite}",
            ],
        )

    train = cfg.env.train
    assert train.backend == "wan_topreward"
    assert OmegaConf.to_container(train.reward_model) == {
        "type": "TOPRewardModel",
        "from_pretrained": "/vlm",
        "success_prob_threshold": 0.46,
        "window_frames": 16,
        "fps": 2.0,
        "dtype": "bfloat16",
        "attn_implementation": "eager",
    }
    assert cfg.runner.logger.experiment_name == experiment
    assert (cfg.actor.model.model_path, train.wan_wm_hf_ckpt_path) == (
        f"/sft-{suite}",
        f"/wan-{suite}",
    )
    built = {}
    monkeypatch.setattr(
        backend_module, "TOPRewardModel", lambda **kwargs: built.update(kwargs)
    )
    backend_module.WanTopRewardBackend.load_reward_model(train)
    assert (built["model_path"], built["dtype"], built["attn_implementation"]) == (
        "/vlm",
        "bfloat16",
        "eager",
    )


def test_a_restarted_slot_drops_its_cached_frames(backend_module):
    backend = backend_module.WanTopRewardBackend.__new__(
        backend_module.WanTopRewardBackend
    )
    backend.chunk = CHUNK
    backend._sessions = {0: {}, 1: {}, 2: {}}
    scorer = _StubbedScorer([np.log(0.1)] * (2 * NUM_ENVS))
    env = types.SimpleNamespace(
        num_envs=NUM_ENVS,
        task_descriptions=["a", "b", "c"],
        reward_model=scorer,
    )

    instructions = backend.reward_instructions(env)
    scorer.predict_rew(_obs(-1.0), instructions)
    backend.close_session([1])
    scorer.predict_rew(_obs(1.0), backend.reward_instructions(env))

    assert instructions == ["a"] * CHUNK + ["b"] * CHUNK + ["c"] * CHUNK
    assert [len(frames) for frames, _ in scorer.calls[NUM_ENVS:]] == [
        WINDOW,
        CHUNK,
        WINDOW,
    ]
    assert 1 not in backend._sessions
