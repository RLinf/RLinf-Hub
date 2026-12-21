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

"""Pool-scored reward against a fake pool, registration, prompt rendering and the recipe."""

import importlib.util
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from insync import reward as insync_reward
from omegaconf import OmegaConf
from PIL import Image

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def pool():
    """Fake InSync pool: state 0 scores 1.0, state 1 fails once then scores -0.5,
    state 2 always fails, state 3 answers 503 once then scores 0.0, and states
    4-7 always answer with a malformed or failed response."""
    calls = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state = body["state_idx"]
            calls[state] = calls.get(state, 0) + 1
            status = 200
            if state == 0:
                out = {"reward": 1.0, "success": True, "violations": 0}
            elif state == 1 and calls[state] > 1:
                out = {"reward": -0.5, "success": False, "violations": 1}
            elif state == 3:
                if calls[state] == 1:
                    status, out = 503, {"error": "no_free_worker"}
                else:
                    out = {"reward": 0.0, "success": False, "violations": 0}
            elif state == 4:
                out = b'{"reward": 1e999}'  # parses as inf
            elif state == 5:
                out = {"success": True}
            elif state == 6:
                status, out = 500, {"detail": "internal"}
            elif state == 7:
                out = [1.0]
            else:
                out = {"error": "worker crashed"}
            data = out if isinstance(out, bytes) else json.dumps(out).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", calls
    server.shutdown()


def _reward(url, monkeypatch):
    monkeypatch.setattr(insync_reward.time, "sleep", lambda s: None)
    return insync_reward.InsyncReward(OmegaConf.create({"pool_url": url, "retries": 3}))


def test_insync_reward_scores_through_pool(pool, monkeypatch):
    url, calls = pool
    reward = _reward(url, monkeypatch)

    scores = reward.get_reward(["plan a", "plan b"], [0, "1"])

    assert scores == [1.0, -0.5]
    assert calls == {0: 1, 1: 2}


def test_insync_reward_raises_when_unscored(pool, monkeypatch):
    url, calls = pool
    reward = _reward(url, monkeypatch)

    with pytest.raises(RuntimeError, match="worker crashed"):
        reward.get_reward(["plan c"], [2])
    assert calls == {2: 3}

    dead = _reward("http://127.0.0.1:1", monkeypatch)
    with pytest.raises(RuntimeError, match="did not score state 0"):
        dead.get_reward(["plan a"], [0])


def test_insync_reward_retries_a_503_error(pool, monkeypatch):
    url, calls = pool
    reward = _reward(url, monkeypatch)

    assert reward.get_reward(["plan d"], [3]) == [0.0]
    assert calls == {3: 2}


@pytest.mark.parametrize(
    ("state", "error"),
    [
        (4, "finite reward"),
        (5, "expected \\{'reward'"),
        (6, "500"),
        (7, "expected \\{'reward'"),
    ],
)
def test_a_malformed_or_failed_pool_answer_is_retried_then_fails(
    pool, monkeypatch, state, error
):
    url, calls = pool
    reward = _reward(url, monkeypatch)

    with pytest.raises(RuntimeError, match=error):
        reward.get_reward(["plan e"], [state])
    assert calls == {state: 3}


@pytest.mark.parametrize(
    ("answers", "error"),
    [
        ([0], "Expected 2 answers .*, got 1$"),
        (None, "Expected 2 answers .*, got None$"),
        ([0, "kitchen"], "buffer state indices"),
    ],
)
def test_answers_must_be_one_state_index_per_completion(answers, error, monkeypatch):
    reward = _reward("http://127.0.0.1:1", monkeypatch)

    with pytest.raises(ValueError, match=error):
        reward.get_reward(["plan a", "plan b"], answers)


@pytest.mark.parametrize(
    ("config", "error"),
    [
        ({"pool_url": ""}, "pool_url"),
        ({"pool_url": None}, "pool_url"),
        ({"max_workers": 0}, "max_workers >= 1"),
        ({"retries": 0}, "retries >= 1"),
        ({"timeout": 0}, "timeout > 0"),
        ({"timeout": float("inf")}, "timeout > 0"),
    ],
)
def test_invalid_reward_settings_are_rejected(config, error):
    with pytest.raises(ValueError, match=error):
        insync_reward.InsyncReward(OmegaConf.create(config))


def _stub_math_verifier(monkeypatch):
    # rlinf.algorithms.rewards imports the math reward, whose verifier needs
    # packages from RLinf's reasoning install.
    for name, attrs in (
        ("latex2sympy2", {"latex2sympy": None}),
        ("word2number", {"w2n": None}),
    ):
        if importlib.util.find_spec(name) is None:
            monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))


def test_register_adds_the_reward_and_the_dataset_and_is_idempotent(monkeypatch):
    _stub_math_verifier(monkeypatch)
    import insync
    from insync.dataset import InsyncPlannerDataset
    from rlinf.algorithms.rewards import get_rule_based_reward_class
    from rlinf.data.datasets.vlm.registry import VLMDatasetRegistry
    from rlinf.scheduler.cluster import load_user_extension_module

    monkeypatch.setenv("RLINF_EXT_MODULE", "insync")
    load_user_extension_module()
    # load_user_extension_module calls register() once per module, so call it again directly.
    insync.register()

    assert get_rule_based_reward_class("insync") is insync_reward.InsyncReward
    assert VLMDatasetRegistry.registry["insync"] is InsyncPlannerDataset


def test_register_fails_when_another_reward_holds_the_name(monkeypatch):
    _stub_math_verifier(monkeypatch)
    import insync
    from rlinf.algorithms.rewards import reward_registry

    monkeypatch.setitem(reward_registry, "insync", object)
    with pytest.raises(AssertionError, match="already registered"):
        insync.register()


@pytest.mark.parametrize(
    "template_kwargs", [None, {}, {"enable_thinking": False, "custom_flag": "x"}]
)
def test_the_dataset_passes_apply_chat_template_kwargs(tmp_path, template_kwargs):
    from insync.dataset import InsyncPlannerDataset

    captured = {}

    class _Processor:
        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, **kwargs
        ):
            captured["kwargs"] = kwargs
            return "rendered"

        def __call__(self, *, text, images, **kwargs):
            return {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.ones(1, 3, dtype=torch.long),
            }

    data_path = tmp_path / "train.jsonl"
    data_path.write_text(json.dumps({"prompt": "<image>Plan the task."}) + "\n")
    data_cfg = {
        "use_chat_template": True,
        "image_keys": [],
        "prompt_key": "prompt",
        "max_prompt_length": 16,
    }
    if template_kwargs is not None:
        data_cfg["apply_chat_template_kwargs"] = template_kwargs
    cfg = OmegaConf.create({"data": data_cfg, "rollout": {"rollout_backend": "sglang"}})
    dataset = InsyncPlannerDataset(str(data_path), cfg, SimpleNamespace(eos_token_id=0))
    dataset._processor = _Processor()

    ids, length, rendered, _ = dataset.encode_prompt(
        "<image>Plan the task.", [Image.new("RGB", (2, 2))]
    )

    assert captured["kwargs"] == (template_kwargs or {})
    assert rendered == "rendered"
    assert ids.tolist() == [1, 2, 3] and length == 3


@pytest.mark.parametrize(
    ("use_chat_template", "template_kwargs", "error", "match"),
    [
        (True, ["enable_thinking"], TypeError, "a mapping, got ListConfig"),
        (True, {"tokenize": True}, ValueError, "cannot set \\['tokenize'\\]"),
        (False, {"enable_thinking": False}, ValueError, "use_chat_template is False"),
    ],
)
def test_the_dataset_rejects_apply_chat_template_kwargs_it_cannot_pass(
    tmp_path, use_chat_template, template_kwargs, error, match
):
    from insync.dataset import InsyncPlannerDataset

    data_path = tmp_path / "train.jsonl"
    data_path.write_text(json.dumps({"prompt": "Plan the task."}) + "\n")
    cfg = OmegaConf.create(
        {
            "data": {
                "use_chat_template": use_chat_template,
                "apply_chat_template_kwargs": template_kwargs,
                "image_keys": [],
                "prompt_key": "prompt",
                "max_prompt_length": 16,
            }
        }
    )

    with pytest.raises(error, match=match):
        InsyncPlannerDataset(str(data_path), cfg, SimpleNamespace(eos_token_id=0))


def test_the_recipe_composes_on_rlinf_and_selects_the_extension():
    from hydra import compose, initialize_config_dir

    if "RLINF_PATH" not in os.environ:
        pytest.skip("RLINF_PATH is not set")
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.1"):
        cfg = compose(config_name="qwen3.5-4b-grpo-fsdp-insync")

    assert cfg.reward.reward_type == "insync"
    assert cfg.data.type == "vlm" and cfg.data.dataset_name == "insync"
    assert cfg.data.apply_chat_template_kwargs.enable_thinking is False
    assert cfg.actor.fsdp_config.strategy == "fsdp2"
    assert cfg.inference.fsdp_config is not None
