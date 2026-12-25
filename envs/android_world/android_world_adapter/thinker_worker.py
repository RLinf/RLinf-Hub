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


"""Serve an isolated, single-device Qwen3-Omni Thinker on a Unix socket."""

import argparse
import base64
import io
import json
import logging
import math
import os
import re
import socketserver
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from .admission import claim, digest, encode, file_digest, input_record
from .local_inference import decoding
from .sampling import Action


def load_worker(model_dir: Path, manifest: Path, device: str):
    """Load a pinned local checkpoint and construct the immutable recipe."""
    import torch
    import xgrammar as xg
    from transformers import (
        AutoProcessor,
        GenerationConfig,
        Qwen3OmniMoeConfig,
        Qwen3OmniMoeThinkerForConditionalGeneration,
    )

    files = json.loads(manifest.read_bytes())
    names = {f.name for f in model_dir.iterdir() if f.is_file()}
    with ThreadPoolExecutor(max_workers=4) as pool:
        if set(files) != names or list(
            pool.map(file_digest, (model_dir / k for k in files))
        ) != list(files.values()):
            raise ValueError("Checkpoint file set or digest changed")
    logging.getLogger(__name__).warning("Verified %d checkpoint files", len(files))
    p = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    config = Qwen3OmniMoeConfig.from_pretrained(model_dir).thinker_config
    model, info = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
        model_dir,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
        output_loading_info=True,
        local_files_only=True,
    )
    if (
        info["missing_keys"]
        or info["mismatched_keys"]
        or info["error_msgs"]
        or any(
            not key.startswith(("talker.", "code2wav."))
            for key in info["unexpected_keys"]
        )
    ):
        raise ValueError("Incomplete Thinker checkpoint")
    model.eval()
    eos = p.tokenizer.eos_token_id
    compiler = xg.GrammarCompiler(
        xg.TokenizerInfo.from_huggingface(
            p.tokenizer,
            vocab_size=model.get_output_embeddings().weight.shape[0],
            stop_token_ids=[eos],
        ),
        max_threads=2,
    )
    runtime = {
        k: version(k)
        for k in ["torch", "transformers", "xgrammar", "tokenizers", "pillow"]
    }
    runtime.update(device=device, precision="bf16", worker=file_digest(Path(__file__)))
    recipe = {
        "policy": digest(encode(files)),
        "template": digest(encode(p.chat_template)),
        "tokenizer": digest(p.tokenizer.backend_tokenizer.to_str().encode()),
        "processor": digest(encode([files["preprocessor_config.json"], runtime])),
        "runtime": runtime,
        "eos": eos,
    }

    # Reuse the compiled grammar, never the per-request token matcher.
    compile_schema = lru_cache(maxsize=1)(compiler.compile_json_schema)

    @torch.inference_mode()
    def generate(req):
        from PIL import Image

        seed = req["seed"]
        cfg = decoding(req["schema"])
        start = time.perf_counter()
        grammar = compile_schema(cfg["json_schema"])
        compiled = time.perf_counter()
        prompt = req["prompt"]
        history = [
            (base64.b64decode(b, validate=True), Action(**a)) for b, a in req["history"]
        ]
        png = base64.b64decode(req["image"], validate=True)
        inputs = input_record(png, prompt, history)
        images = []
        content = []

        def frame(data, caption):
            images.append(Image.open(io.BytesIO(data)).convert("RGB"))
            content.extend(
                [{"type": "image", "image": "local"}, {"type": "text", "text": caption}]
            )

        for data, action in history:
            frame(
                data,
                "Action taken on the preceding screen (pixels): "
                + json.dumps(action.as_dict()),
            )
        frame(png, ("Current screen. " if history else "") + prompt)
        text = p.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        x = p(text=text, images=images, return_tensors="pt")
        processor_ids = x["input_ids"][0].tolist()
        x = {
            k: t.to(device, dtype=torch.bfloat16 if t.is_floating_point() else t.dtype)
            for k, t in x.items()
        }
        options = {
            k: v
            for k, v in cfg.items()
            if k not in ("engine", "distribution", "json_schema")
        }
        gen = GenerationConfig(
            **options,
            eos_token_id=eos,
            pad_token_id=p.tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
            output_logits=True,
        )
        prepared = time.perf_counter()
        torch.manual_seed(seed)
        y = model.generate(
            **x,
            generation_config=gen,
            logits_processor=[xg.contrib.hf.LogitsProcessor(grammar)],
        )
        prefix = y.sequences[0, : len(processor_ids)].tolist()
        ids = y.sequences[0, len(prefix) :].tolist()
        if prefix != processor_ids or not ids or ids[-1] != eos or eos in ids[:-1]:
            raise ValueError("Unexpected prefix or incomplete generation")
        answer = p.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        def probabilities(scores):
            return [
                math.log(float(s.softmax(-1)[0, i]))
                for s, i in zip(scores, ids, strict=True)
            ]

        behavior = probabilities(y.scores)
        raw = [
            float(s[0].float().log_softmax(-1)[i])
            for s, i in zip(y.logits, ids, strict=True)
        ]
        trace = dict(
            **recipe,
            request_id=req["id"],
            seed=seed,
            input_sha256=digest(encode(inputs)),
            text_sha256=digest(answer.encode()),
            input_ids=prefix,
            processor_ids=processor_ids,
            output_ids=ids,
            logprobs=behavior,
            loss_mask=[1] * len(ids),
            decoding=encode(cfg).decode(),
        )
        record = {
            "training_trace": trace,
            "raw_logprobs": raw,
            "inputs": inputs,
            "grid": x["image_grid_thw"].tolist(),
            "text": answer,
        }
        print(
            f"generation {req['id']} grammar={compiled - start:.4f} "
            f"prepare={prepared - compiled:.4f} decode_and_score={time.perf_counter() - prepared:.4f} "
            f"tokens={len(ids)}",
            flush=True,
        )
        return record, {
            "id": req["id"],
            "text": answer,
            "input_ids": prefix,
            "output_ids": ids,
            "logprobs": behavior,
        }

    return recipe, generate


def warmup(generate, *, size, schema):
    """Exercise a full constrained turn before publishing worker readiness."""
    from PIL import Image

    image = io.BytesIO()
    Image.new("RGB", tuple(size), "gray").save(image, format="PNG")
    generate(
        {
            "id": "warmup",
            "seed": 0,
            "schema": schema,
            "prompt": 'Wait for the screen. Return only {"type":"wait"}.',
            "image": base64.b64encode(image.getvalue()).decode("ascii"),
            "history": [],
        }
    )


def serve(root: Path, recipe: dict, generate) -> None:
    """Publish receipts before returning responses. Never retry a request."""

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.request.settimeout(120)
            try:
                req = json.loads(self.rfile.readline(64 << 20))
                rid = req["id"]
                if not re.fullmatch(r"aw_[a-f0-9]{32}", rid):
                    raise ValueError("Invalid request ID")
                claim(root / (rid + ".request"), {"id": rid, "seed": req["seed"]})
                record, reply = generate(req)
                claim(root / (rid + ".json"), record)
            except Exception:
                logging.getLogger(__name__).exception("Local generation failed")
                reply = {"error": "generation failed"}
            self.wfile.write(encode(reply) + b"\n")

    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    with socketserver.UnixStreamServer(str(root / "worker.sock"), Handler) as server:
        claim(root / "recipe.json", recipe)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument(
        "--warmup", type=Path, help="JSON with size [width, height] and action schema"
    )
    args = parser.parse_args()
    os.umask(0o077)
    recipe, generate = load_worker(args.model, args.manifest, args.device)
    if args.warmup:
        warmup(generate, **json.loads(args.warmup.read_bytes()))
    serve(args.root, recipe, generate)
