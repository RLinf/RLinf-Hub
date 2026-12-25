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


"""Contract checks for the separate worker and sampler views of one turn."""

import pytest
from android_world_adapter.admission import claim, digest, encode, input_record
from android_world_adapter.local_inference import LocalBackend, decoding
from android_world_adapter.sampling import Action


@pytest.mark.parametrize(
    "fault",
    [
        "clean",
        "image",
        "history",
        "prompt",
        "rid",
        "seed",
        "policy",
        "text",
        "schema",
        "prob",
        "nan",
        "token",
        "mask",
        "processor",
        "eos",
        "missing",
    ],
)
def test_receipt_before_dispatch(tmp_path, fault):
    recipe = {
        "policy": "checkpoint",
        "processor": "grid",
        "tokenizer": "vocab",
        "template": "chat",
        "eos": 7,
    }
    backend = LocalBackend(tmp_path, recipe).with_schema({"type": "object"})
    inputs = input_record(b"img", "task", [(b"previous", Action("wait"))])
    rid = "aw_" + "f" * 32
    reply = {
        "id": rid,
        "text": '{"type":"wait"}',
        "input_ids": [8, 9],
        "output_ids": [4, 7],
        "logprobs": [-0.7, 0.0],
    }
    trace = {
        **recipe,
        "request_id": rid,
        "seed": 315,
        "text_sha256": digest(reply["text"].encode()),
        "input_sha256": digest(encode(inputs)),
        "input_ids": [8, 9],
        "processor_ids": [8, 9],
        "output_ids": [4, 7],
        "loss_mask": [1, 1],
        "logprobs": [-0.7, 0.0],
        "decoding": encode(decoding(backend.schema)).decode(),
    }
    if fault in inputs:
        inputs[fault] = None
    elif fault == "rid":
        reply["id"] = "unrelated"
    elif fault == "seed":
        trace["seed"] = 314
    elif fault == "policy":
        trace["policy"] = "different"
    elif fault == "text":
        reply["text"] += " "
    elif fault == "schema":
        backend = backend.with_schema({"type": "array"})
    elif fault == "prob":
        reply["logprobs"][0] = -0.6
    elif fault == "nan":
        reply["logprobs"][0] = float("nan")
    elif fault == "token":
        reply["output_ids"][0] = 3
    elif fault == "mask":
        trace["loss_mask"] = [1, 0]
    elif fault == "processor":
        trace["processor_ids"] = [1, 2]
    elif fault == "eos":
        trace["output_ids"][-1] = reply["output_ids"][-1] = 1
    if fault != "missing":
        claim(tmp_path / (rid + ".json"), {"training_trace": trace})
    if fault == "clean":
        output = backend.verify(reply, rid, 315, inputs)
        assert output.training_trace == trace and output.request_id == rid
        assert output.finish_reason == "stop" and output.text == reply["text"]
    else:
        with pytest.raises((ValueError, FileNotFoundError)):
            backend.verify(reply, rid, 315, inputs)


def test_warmup_uses_the_requested_screen_and_action_schema():
    import base64
    import io

    from android_world_adapter.thinker_worker import warmup
    from PIL import Image

    requests = []
    schema = {"type": "object"}
    warmup(requests.append, size=[24, 48], schema=schema)
    (request,) = requests
    assert request["schema"] == schema
    assert request["id"] == "warmup" and request["history"] == []
    with Image.open(io.BytesIO(base64.b64decode(request["image"]))) as image:
        assert image.size == (24, 48) and image.mode == "RGB"
