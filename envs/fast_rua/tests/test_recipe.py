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

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from fast_rua.episode import command, verdict
from fast_rua.inputs import check_staleness, states
from fast_rua.render import delta, parse_reply
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def test_training_split():
    data = states()
    assert (
        hashlib.sha256(data).hexdigest()
        == "bddf2d64f7d63b98663a92b4aec96bbd78399de0f31fdd8ab104350746df18ed"
    )
    samples = {json.loads(line)["answer"] for line in data.splitlines()}
    assert len(samples) == 1400
    assert {int(x.split(":")[1]) for x in samples} == set(range(35))


def test_config(monkeypatch):
    for key, value in dict(
        RUA_ACTORS="4-7", RUA_ROLLOUTS="0-1", RUA_OUTPUT="run", RUA_MODEL="model"
    ).items():
        monkeypatch.setenv(key, value)
    cfg = OmegaConf.load(ROOT / "configs/grpo.yaml")
    OmegaConf.resolve(cfg)
    assert cfg.actor.model.model_path == cfg.rollout.model.model_path == "model"
    assert cfg.data.train_data_paths == ["run/states.jsonl"]
    assert cfg.data.rollout_batch_size * cfg.algorithm.group_size == 256
    assert cfg.rollout.return_logprobs and not cfg.algorithm.recompute_logprobs
    check_staleness(cfg)
    cfg.agentloop.max_actor_accept_staleness = 1
    with pytest.raises(ValueError, match="exceeds"):
        check_staleness(cfg)


def test_turn_delta():
    def render(messages, tools=None, gen=True):
        return "".join(str(m["content"]) for m in messages) + (
            "assistant:" if gen else ""
        )

    first = [{"role": "user", "content": "goal"}]
    assert delta(render, None, None, 7, first, None) == ("goalassistant:", [])
    next_turn = first + [
        {"role": "assistant", "content": "tool call"},
        {
            "role": "tool",
            "content": [
                {"type": "image_url", "image_url": {"url": url}}
                for url in ("left", "right")
            ],
        },
    ]
    text, images = delta(render, first, [7], 7, next_turn, None)
    assert images == ["left", "right"] and text.startswith("\n")
    assert "goal" not in text and "tool call" not in text
    with pytest.raises(ValueError, match="history_changed"):
        delta(render, first, [7], 7, next_turn[1:], None)


def test_tool_call():
    text, calls = parse_reply(
        "<tool_call><function=act><parameter=x>3</parameter></function></tool_call><|im_end|>",
        [
            {
                "function": {
                    "name": "act",
                    "parameters": {"properties": {"x": {"type": "integer"}}},
                }
            }
        ],
    )
    assert text == ""
    assert json.loads(calls[0]["function"]["arguments"]) == {"x": 3}


def test_harness_boundary(monkeypatch):
    monkeypatch.setenv("SAM3_URL", "http://127.0.0.1:18301")
    cfg = OmegaConf.load(ROOT / "configs/grpo.yaml")
    request = dict(
        task="libero_goal_t0",
        seed=0,
        api_base="http://127.0.0.1:18791/t/key/v1",
        settings=cfg.agentloop.episode_settings,
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp)
        args = command(request, path)
        assert "rua_harness.benches.run" in args and "max_turns=30" in args
        with pytest.raises(ValueError):
            command(dict(request, seed=40), path)
        with pytest.raises(ValueError):
            verdict(path)
        result = path / "result.json"
        for success in (True, False):
            result.write_text(json.dumps({"success": success}))
            assert verdict(path) is success
        result.write_text('{"success":"false"}')
        with pytest.raises(ValueError):
            verdict(path)
