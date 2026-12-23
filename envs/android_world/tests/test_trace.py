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

"""Offline contracts for server IDs, decoding provenance and reset isolation."""

import json
from types import SimpleNamespace as NS

import pytest
from android_world_adapter import sglang_trace
from android_world_adapter.admission import file_digest
from android_world_adapter.cold_start import clone_image, fingerprint
from android_world_adapter.sampling import Action, action_schema
from android_world_adapter.vlm_step import SGLangBackend


@pytest.mark.parametrize(
    "fault,error",
    [
        ("ok", None),
        ("history", "Invalid worker trace"),
        ("missing", "Invalid worker trace"),
        ("token", "Token accounting mismatch"),
        ("prob", "Invalid behavior probability"),
        ("seed", "Unverified sampling configuration"),
        ("policy", "Invalid worker trace"),
        ("schema", "Decoding configuration"),
        ("count", "Decoding configuration"),
        ("id", "Invalid worker trace"),
        ("late", "Invalid worker trace"),
        ("config", "Decoding configuration"),
        ("retraction", "Unverified sampling configuration"),
        ("short_processor", "Incomplete processor IDs"),
        ("bad_processor", "Incomplete processor IDs"),
        ("mask", "Incomplete processor IDs"),
        ("reported_probability", "inconsistent behavior logprobs"),
        ("malformed_logprobs", "inconsistent behavior logprobs"),
    ],
)
def test_traced_request(tmp_path, monkeypatch, fault, error):
    recipe = {k: k + "-id" for k in ("policy", "processor", "tokenizer", "template")}
    monkeypatch.setenv("AW_TRACE_ROOT", str(tmp_path))
    (tmp_path / "recipe.json").write_text(json.dumps(recipe))
    schema = action_schema((100, 100), normalized=True, allowed_apps=())
    engine = SGLangBackend(
        "test", temperature=0.7, top_p=0.95, trace_recipe=recipe
    ).with_schema(schema)

    def post(*args, **kwargs):
        p = kwargs["json"]
        assert p["logprobs"] and p["rid"].startswith("aw_")
        conf = NS(
            sampling_seed=p["seed"],
            temperature=0.7,
            top_p=0.95,
            top_k=1 << 30,
            min_p=0,
            max_new_tokens=p["max_tokens"],
            json_schema=json.dumps(schema),
            presence_penalty=0,
            frequency_penalty=0,
            repetition_penalty=1,
            ignore_eos=False,
        )
        if fault == "config":
            conf.top_p = 0.9
        elif fault == "seed":
            conf.sampling_seed += 1
        elif fault == "schema":
            conf.json_schema = "{}"
        req = NS(
            rid=p["rid"],
            sampling_params=conf,
            origin_input_ids=[100, 101],
            origin_input_ids_unpadded=[1, 2],
        )
        sglang_trace.capture(req)
        with pytest.raises(FileExistsError):
            sglang_trace.capture(req)
        output = '{"type":"completed"}'
        raw = {
            "text": output,
            "output_ids": [13, 17],
            "meta_info": {
                "id": p["rid"],
                "completion_tokens": 2,
                "prompt_tokens": 2,
                "output_token_logprobs": [[-0.25, 13, "part"], [0.0, 17, "end"]],
            },
        }
        if fault == "token":
            raw["output_ids"][1] = 18
        elif fault == "prob":
            raw["meta_info"]["output_token_logprobs"][0][0] = float("nan")
        elif fault == "retraction":
            raw["meta_info"]["num_retractions"] = 1
        elif fault == "history":
            p["messages"][0]["content"][1]["text"] = "{}"
        trace = sglang_trace.finish(p, raw)
        assert trace["processor_ids"] == [1, 2]
        if fault == "policy":
            trace["policy"] = "different"
        elif fault == "short_processor":
            trace["processor_ids"].pop()
        elif fault == "bad_processor":
            trace["processor_ids"][0] = -1
        elif fault == "mask":
            trace["loss_mask"][1] = 0
        elif fault == "missing":
            trace = None
        elif fault == "late":
            output = '{"type":"wait"}'
        reported = -0.1 if fault == "reported_probability" else -0.25
        choice = {
            "message": {"content": output},
            "finish_reason": "stop",
            "logprobs": {"content": [{"logprob": reported}, {"logprob": 0.0}]},
        }
        if fault == "malformed_logprobs":
            choice["logprobs"] = [-0.25, 0.0]
        result = {
            "id": "old" if fault == "id" else p["rid"],
            "training_trace": trace,
            "choices": [choice],
            "usage": {
                "completion_tokens": 2,
                "prompt_tokens": 3 if fault == "count" else 2,
            },
        }
        return NS(status_code=200, json=lambda: result)

    monkeypatch.setattr("requests.post", post)

    def run():
        return engine.infer_with_history(b"now", "go", ((b"previous", Action("wait")),))

    if error is None:
        result = run()
        assert result.training_trace["output_ids"] == [13, 17]
        assert result.training_trace["logprobs"] == [-0.25, 0.0]
    else:
        with pytest.raises(ValueError, match=error):
            run()


def test_unsolicited_trace_cannot_enable_training(monkeypatch):
    from tests.test_admission import output

    reply = output(b"png", "prompt", '{"type":"completed"}', 1)
    data = {
        "id": reply.request_id,
        "choices": [{"message": {"content": reply.text}, "finish_reason": "stop"}],
        "training_trace": reply.training_trace,
    }
    monkeypatch.setattr(
        "requests.post", lambda *a, **kw: NS(status_code=200, json=lambda: data)
    )
    result = SGLangBackend("test")(b"png", "prompt")
    assert result.text == reply.text and result.training_trace is None


def test_fingerprint_binds_hidden_state_and_seed(tmp_path):
    s = NS(
        task=NS(params={"case": 5}, goal="open"),
        env=NS(logical_screen_size=(9, 12)),
        video=NS(directory=tmp_path),
    )

    def get(seed=3, enabled=True, base="a"):
        return fingerprint(s, {"disk": base}, seed, lambda _: {"enabled": enabled})

    a = get()
    assert a == file_digest(tmp_path / "initial.json") == get()
    assert len({a, get(4), get(enabled=False), get(base="b")}) == 4
    s.task.params["case"] = 6
    assert get() != a
    conflict = iter([{"value": 1}, {"value": 2}])
    with pytest.raises(ValueError):
        fingerprint(s, {}, 3, lambda _: next(conflict))


@pytest.mark.parametrize("separator", ["=", " = "])
def test_cold_image_copies_all_writable_state(tmp_path, monkeypatch, separator):
    monkeypatch.delenv("ANDROID_HOME", raising=False)
    monkeypatch.setenv("ANDROID_SDK_ROOT", str(tmp_path))
    src = tmp_path / "test.avd"
    src.mkdir()
    (tmp_path / "test.ini").write_text(f"target{separator}android-33")
    (src / "config.ini").write_text(f"image.sysdir.1{separator}system/")
    (src / "userdata-qemu.img").write_bytes(b"base")
    (tmp_path / "system").mkdir()
    for filename in ("system.img", "vendor.img", "ramdisk.img", "kernel-ranchu"):
        (tmp_path / "system" / filename).write_bytes(b"system")

    def make(name):
        home = tmp_path / name
        home.mkdir()
        return clone_image(src, home)

    a = make("one")
    assert a["target"] == "target=android-33"
    (tmp_path / "one" / src.name / "userdata-qemu.img").write_bytes(b"mutated")
    assert a == make("two")
    (src / "userdata-qemu.img").write_bytes(b"new")
    assert a != make("three")
    (src / "hardware-qemu.ini.lock").touch()
    with pytest.raises(RuntimeError):
        make("running")


def test_same_window_probe_never_suppresses_forwarder(monkeypatch):
    from android_world_adapter import device_evidence as evidence

    from tests.test_video_recovery import make_tree

    forest = make_tree()
    forest.windows[0].is_active = forest.windows[0].is_focused = True
    for node in forest.windows[0].tree.nodes:
        node.package_name = "pkg"
    monkeypatch.setattr(evidence, "_foreground", lambda env: "pkg")
    monkeypatch.setattr(evidence, "_resumed_package", lambda env: "pkg")
    monkeypatch.setattr(evidence, "_labels", lambda s, pkg: set(s.ui_elements))
    monkeypatch.setattr(
        evidence, "_shell", lambda *args: pytest.fail("in-session dump")
    )
    result = evidence.visible_effect(
        NS(env=object()),
        Action("click", 75, 101),
        NS(ui_elements=["old"], forest=forest),
        NS(ui_elements=["new"], forest=forest),
    )
    assert result is None


@pytest.mark.parametrize("mode", ["valid", "malformed", "missing", "foreign"])
def test_terminal_dump_is_fresh_and_disposable(monkeypatch, mode):
    from android_world_adapter import device_evidence as evidence

    calls = []

    def shell(env, *args):
        calls.append(args)
        if args[0] == "uiautomator":
            return "dumped to: " + args[-1] if mode != "missing" else "error"
        if args[0] == "cat":
            return (
                '<hierarchy><node text="now"/></hierarchy>'
                if mode == "valid"
                else "<bad>"
            )
        assert args[:2] == ("rm", "-f")
        return ""

    monkeypatch.setattr(evidence, "_shell", shell)
    session = NS(env=object(), requires_initial_file=mode != "foreign")
    if mode == "foreign":
        with pytest.raises(ValueError):
            evidence.final_xml(session)
        assert not calls
        return
    for _ in range(2):
        assert evidence.final_xml(session) == (
            [{"text": "now"}] if mode == "valid" else []
        )
    names = [args[-1] for args in calls if args[0] == "uiautomator"]
    assert len(set(names)) == 2 and all(name.endswith(".xml") for name in names)
    assert [args[-1] for args in calls if args[0] == "rm"] == names
    assert [args[-1] for args in calls if args[0] == "cat"] == (
        [] if mode == "missing" else names
    )
