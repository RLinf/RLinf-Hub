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

"""Render InSync RL buffer states into the parquet format of RLinf's VLM dataset.

Run from InSync's ``embodiedbench/`` directory in its ``embench`` environment with
``PYTHONPATH=.``, with an environment pool serving ``/frame``. Each row holds
``prompt`` (``<image>`` plus EmbodiedBench's planner prompt), ``images`` (the start
frame as the JPEG bytes the pool saved) and ``answer`` (the buffer state index that
the ``insync`` reward sends to ``/score``).
"""

import argparse
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from insync_eb.prompt import harness_prompt
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--buffer", required=True, help="InSync RL buffer.jsonl")
    parser.add_argument("--out", required=True, help="output parquet path")
    parser.add_argument("--pool-url", default="http://localhost:18765")
    parser.add_argument("--start", type=int, default=0, help="first state index")
    parser.add_argument("--count", type=int, default=None, help="number of states")
    args = parser.parse_args()
    if args.start < 0:
        parser.error(f"--start must be >= 0, got {args.start}")
    if args.count is not None and args.count <= 0:
        parser.error(f"--count must be > 0, got {args.count}")
    pool_url = args.pool_url.rstrip("/")

    with open(args.buffer) as f:
        states = [json.loads(line) for line in f]
    end = len(states) if args.count is None else args.start + args.count
    requested = range(args.start, min(end, len(states)))
    if not requested:
        parser.error(f"--start {args.start} is past the {len(states)} buffer states")
    todo, images, errors = list(requested), {}, {}

    def frame(i):
        try:
            resp = requests.post(
                f"{pool_url}/frame", json={"state_idx": i}, timeout=1800
            )
            out = resp.json()
            if not 200 <= resp.status_code < 300 or not isinstance(out, dict):
                return i, None, f"HTTP {resp.status_code}: {out!r}"
            if "error" in out:
                return i, None, out["error"]
            path = out.get("path")
            if not isinstance(path, str) or not os.path.isfile(path):
                return i, None, f"no frame file at {path!r}"
            with open(path, "rb") as f:
                image = f.read()
            with Image.open(io.BytesIO(image)) as im:
                im.verify()
            return i, image, None
        except (requests.RequestException, OSError, ValueError, SyntaxError) as e:
            return i, None, repr(e)

    # Retry missing frames with fewer requests in flight, as InSync's rl_dataset.py does.
    for inflight in (16, 8, 4):
        with ThreadPoolExecutor(max_workers=inflight) as ex:
            for i, image, error in ex.map(frame, todo):
                if image is None:
                    errors[i] = error
                else:
                    images[i] = image
        todo = [i for i in todo if i not in images]
        if not todo:
            break

    # InSync's rl_dataset.py also stops above 5 %; a few states whose replay fails are dropped.
    if len(todo) > 0.05 * len(requested):
        raise SystemExit(
            f"{len(todo)} of {len(requested)} states have no frame from {pool_url} "
            f"(> 5 %), e.g. {[(i, errors[i]) for i in todo[:5]]}; "
            f"{args.out} left unchanged"
        )
    rows = []
    for i in sorted(images):
        st = states[i]
        hist = [(h["action_id"], h.get("feedback")) for h in st["hist"]]
        rows.append(
            {
                "prompt": "<image>"
                + harness_prompt(st["skills"], st["instruction"], hist),
                "images": [{"bytes": images[i]}],
                "answer": i,
            }
        )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.out)
    print(f"wrote {len(rows)} rows to {args.out}; no frame for states {todo}")


if __name__ == "__main__":
    main()
