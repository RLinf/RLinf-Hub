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


"""Local, single-worker Transformers sampling with read-only generation records."""

import base64
import json
import secrets
import socket
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

from .admission import encode, input_record, protocol
from .sampling import Action, ModelOutput


def decoding(schema: dict) -> dict:
    """Pin the behavior distribution shared by the client and worker."""
    return {
        "engine": "transformers-xgrammar-sdpa-v1",
        "distribution": "grammar_temperature_top_p_renormalized",
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 0,
        "max_new_tokens": 128,
        "repetition_penalty": 1.0,
        "min_p": None,
        "do_sample": True,
        "num_beams": 1,
        "json_schema": json.dumps(schema, ensure_ascii=False),
    }


@dataclass(frozen=True)
class LocalBackend:
    """Connect to a trusted worker via a private socket and immutable receipts."""

    root: Path
    recipe: dict
    schema: dict | None = None

    def with_schema(self, schema: dict) -> "LocalBackend":
        return replace(self, schema=schema)

    def __call__(self, png: bytes, prompt: str) -> ModelOutput:
        return self.infer_with_history(png, prompt, ())

    def infer_with_history(
        self, png: bytes, prompt: str, history: tuple[tuple[bytes, Action], ...]
    ) -> ModelOutput:
        if not self.schema:
            raise ValueError("Local sampling requires an action schema")
        rid = "aw_" + uuid.uuid4().hex
        seed = secrets.randbits(31)

        def image(b):
            return base64.b64encode(b).decode("ascii")

        request = {
            "id": rid,
            "seed": seed,
            "schema": self.schema,
            "prompt": prompt,
            "image": image(png),
            "history": [[image(frame), action.as_dict()] for frame, action in history],
        }
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(120)
            conn.connect(str(self.root / "worker.sock"))
            conn.sendall(json.dumps(request, allow_nan=False).encode() + b"\n")
            with conn.makefile("rb") as stream:
                reply = json.loads(stream.readline(8 << 20))
        return self.verify(reply, rid, seed, input_record(png, prompt, history))

    def verify(self, reply: dict, rid: str, seed: int, inputs: dict) -> ModelOutput:
        """Compare the response with the worker's separately persisted trace."""
        if reply.get("id") != rid:
            raise ValueError("Missing or mismatched generation")
        record = json.loads((self.root / (rid + ".json")).read_bytes())
        trace = record["training_trace"]
        text = reply["text"]
        ids = reply["output_ids"]
        eos = self.recipe["eos"]
        if (
            protocol(trace, rid, text, inputs) is None
            or trace["seed"] != seed
            or any(
                trace[k] != self.recipe[k]
                for k in ("policy", "processor", "template", "tokenizer")
            )
            or trace["decoding"] != encode(decoding(self.schema)).decode()
            or trace["input_ids"] != reply["input_ids"]
            or trace["output_ids"] != ids
            or trace["loss_mask"] != [1] * len(ids)
            or trace["logprobs"] != reply["logprobs"]
            or ids[-1] != eos
            or eos in ids[:-1]
        ):
            raise ValueError("Invalid local generation evidence")
        return ModelOutput(text, "stop", rid, trace)
