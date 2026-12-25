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

"""Trace hooks for an isolated SGLang 0.5.12.post1 PyTorch sampling server."""

import base64
import hashlib
import json
import math
import os
import re
from pathlib import Path


def _encode(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, allow_nan=False, ensure_ascii=False
    ).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dir() -> Path:
    return Path(os.environ["AW_TRACE_ROOT"])


def capture(req: object) -> None:
    """Save the scheduler sequence after multimodal expansion on rank zero."""
    rid = req.rid
    if not isinstance(rid, str) or not re.fullmatch(r"aw_[a-f0-9]{32}", rid):
        return
    sp = req.sampling_params
    record = {
        "input_ids": list(req.origin_input_ids),
        "processor_ids": list(req.origin_input_ids_unpadded),
        "seed": sp.sampling_seed,
        "config": {
            k: getattr(sp, k)
            for k in (
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "max_new_tokens",
                "json_schema",
                "presence_penalty",
                "frequency_penalty",
                "repetition_penalty",
                "ignore_eos",
            )
        },
    }
    with (_dir() / rid).open("xb") as f:
        f.write(_encode(record))


def _inputs(payload: dict) -> dict:
    (msg,) = payload["messages"]
    content = msg["content"]
    if msg["role"] != "user" or len(content) % 2 or not content:
        raise ValueError("Malformed image history")
    images = []
    history = []
    for item, caption in zip(content[::2], content[1::2], strict=True):
        prefix, data = item["image_url"]["url"].split(",", 1)
        if prefix != "data:image/png;base64":
            raise ValueError("Expected PNG data")
        images.append(_sha(base64.b64decode(data, validate=True)))
        if len(images) < len(content) // 2:
            text = caption["text"]
            action = json.loads(
                text.removeprefix("Action taken on the preceding screen (pixels): ")
            )
            history.append([images[-1], action])
    prompt = content[-1]["text"]
    if history:
        prompt = prompt.removeprefix("Current screen. ")
    return {"image": images[-1], "history": history, "prompt": _sha(prompt.encode())}


def finish(payload: dict, result: dict) -> dict:
    """Bind the raw HTTP body, scheduler input, and per-token sampling results."""
    rid = payload["rid"]
    meta = result["meta_info"]
    if not re.fullmatch(r"aw_[a-f0-9]{32}", rid) or meta["id"] != rid:
        raise ValueError("Unmatched request")
    record = json.loads((_dir() / rid).read_bytes())
    conf = record.pop("config")
    if (
        record["seed"] != payload["seed"]
        or not 0 < conf["top_p"] < 1
        or conf["min_p"] != 0
        or conf["temperature"] <= 0
        or not conf["json_schema"]
        or meta.get("num_retractions", 0) != 0
    ):
        raise ValueError("Unverified sampling configuration")
    ids = result["output_ids"]
    entries = meta["output_token_logprobs"]
    if (
        not ids
        or [e[1] for e in entries] != ids
        or len(ids) != meta["completion_tokens"]
        or len(record["input_ids"]) != meta["prompt_tokens"]
    ):
        raise ValueError("Token accounting mismatch")
    probs = [e[0] for e in entries]
    if not all(math.isfinite(p) and p <= 0 for p in probs):
        raise ValueError("Invalid behavior probability")
    recipe = json.loads((_dir() / "recipe.json").read_bytes())
    return {
        **recipe,
        **record,
        "request_id": rid,
        "input_sha256": _sha(_encode(_inputs(payload))),
        "text_sha256": _sha(result["text"].encode()),
        "output_ids": ids,
        "loss_mask": [1] * len(ids),
        "logprobs": probs,
        "decoding": _encode(
            {
                "engine": "sglang-tp2-pytorch-seeded-v1",
                "distribution": "grammar_temperature_top_p_renormalized",
                **conf,
            }
        ).decode(),
    }


def install(root: Path) -> None:
    """Patch a new disposable copy only, requiring exact upstream source anchors."""
    if (
        not (root / "sglang").is_dir()
        or (root / "sglang").is_symlink()
        or root.resolve() != Path(__file__).resolve().parent
    ):
        raise ValueError("Expected the private staging directory")

    def change(name, source, replacement):
        path = root / "sglang" / "srt" / name
        text = path.read_text()
        if path.is_symlink() or text.count(source) != (
            2 if name == "managers/scheduler.py" else 1
        ):
            raise ValueError(f"Unrecognized source in {name}")
        modified = text.replace(source, replacement)
        compile(modified, str(path), "exec")
        path.write_text(modified)

    change(
        "sampling/sampling_batch_info.py",
        "            if enable_deterministic\n            else None",
        "            if enable_deterministic or all(r.sampling_params.sampling_seed is not None for r in reqs)\n            else None",
    )
    anchor = "    if sampling_seed is None:\n        sampled_index = torch.multinomial(probs_sort, num_samples=1)"
    change(
        "layers/sampler.py",
        anchor,
        "    # Save the normalized weights of this draw for the caller's logprob gather.\n"
        "    probs.scatter_(1, probs_idx, probs_sort / probs_sort.sum(dim=-1, keepdim=True))\n"
        + anchor,
    )
    anchor = "            req.extend_image_inputs(image_inputs)\n            self._maybe_compute_mrope_positions(req)"
    change(
        "managers/scheduler.py",
        anchor,
        anchor
        + "\n            if self.tp_rank == 0 and self.pp_rank == 0:\n                from sglang_trace import capture\n                capture(req)",
    )
    change(
        "entrypoints/openai/protocol.py",
        "class ChatCompletionResponse(BaseModel):",
        "class ChatCompletionResponse(BaseModel):\n    training_trace: Optional[Dict[str, Any]] = None",
    )
    anchor = "        return response\n\n    def _build_chat_response("
    change(
        "entrypoints/openai/serving_chat.py",
        anchor,
        '        if request.rid and isinstance(request.rid, str) and request.rid.startswith("aw_"):\n'
        "            from sglang_trace import finish\n"
        "            response.training_trace = finish(await raw_request.json(),ret[0])\n"
        + anchor,
    )


if __name__ == "__main__":
    install(Path(__file__).parent)
