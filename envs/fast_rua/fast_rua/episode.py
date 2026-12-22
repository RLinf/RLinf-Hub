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

import json
import logging
import os
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory


def verdict(output: Path) -> bool:
    results = list(output.rglob("result.json"))
    if len(results) != 1:
        raise ValueError("expected one episode record")
    record = json.loads(results[0].read_text(encoding="utf-8"))
    if (
        record.get("infrastructure_valid") is False
        or type(record.get("success")) is not bool
    ):
        raise ValueError("invalid episode result")
    return record["success"]


def command(request: dict, output: Path) -> list[str]:
    if not re.fullmatch(r"libero_(spatial|object|goal|10)_t[0-9]", request["task"]):
        raise ValueError("invalid task")
    if type(request["seed"]) is not int or request["seed"] not in range(35):
        raise ValueError("expected training trial 0-34")
    if not re.fullmatch(r"http://127\.0\.0\.1:\d+/t/[\w-]+/v1", request["api_base"]):
        raise ValueError("expected a local trajectory endpoint")
    settings = request["settings"]
    if set(settings) != {
        "max_turns",
        "budget_s",
        "images_max",
        "images_low",
        "images_bytes_max",
    } or not all(type(v) is int and v > 0 for v in settings.values()):
        raise ValueError("expected positive episode limits")
    args = [
        sys.executable,
        "-m",
        "rua_harness.benches.run",
        "--bench",
        "libero",
        "--profile",
        "libero",
        "--task",
        request["task"],
        "--seed",
        str(request["seed"]),
        "--out",
        str(output),
    ]
    options = dict(
        api="openai",
        api_base=request["api_base"],
        api_key_file="",
        model="fast-rua-4b-sft",
        responses="false",
        stream="false",
        sam3_url=os.environ["SAM3_URL"],
        **settings,
    )
    for key, value in options.items():
        args.extend(["--set", f"{key}={value}"])
    return args


class EpisodeHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/episode":
            self.send_error(404)
            return
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 16384:
                raise ValueError("invalid request size")
            request = json.loads(self.rfile.read(size))
            with TemporaryDirectory() as tmp:
                output = Path(tmp)
                subprocess.run(
                    command(request, output),
                    check=True,
                    timeout=2300,
                    env={
                        **os.environ,
                        "OPENAI_API_KEY": "unused",
                        "NO_PROXY": "127.0.0.1",
                    },
                )
                body = json.dumps({"success": verdict(output)}).encode()
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
            logging.exception("LIBERO episode failed")
            self.send_error(500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    for name in ("SAM3_URL", "RUA_HARNESS_LIBERO_PYTHON"):
        if not os.environ.get(name):
            raise SystemExit(f"set {name} before launching")
    ThreadingHTTPServer.request_queue_size = 256
    with ThreadingHTTPServer(("127.0.0.1", 18790), EpisodeHandler) as server:
        server.serve_forever()
