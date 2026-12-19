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

"""Run one visual decision on a dedicated AndroidWorld emulator."""

import argparse
import base64
import json
import os
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import requests
from android_world.env.json_action import JSONAction
from PIL import Image

from android_world_adapter import AndroidWorldSession, Transition


def parse_click(
    reply: str, size: tuple[int, int], *, normalized: bool = False
) -> JSONAction:
    lines = reply.strip().splitlines()
    if len(lines) >= 3 and lines[0] == "```json" and lines[-1] == "```":
        reply = "\n".join(lines[1:-1])
    data = json.loads(reply)
    if not isinstance(data, list) or len(data) != 2:
        raise ValueError("Expected one [x, y] pixel pair")
    for i, (value, limit) in enumerate(zip(data, size, strict=True)):
        if type(value) is not int or not 0 <= value < (1000 if normalized else limit):
            raise ValueError("Invalid click coordinate")
        if normalized:
            data[i] = value * limit // 1000
    return JSONAction(action_type="click", x=data[0], y=data[1])


def chat_completion(
    png: bytes, prompt: str, *, endpoint: str, model: str
) -> tuple[str, str | None]:
    """Return generated text and termination status from a chat endpoint."""
    encoded = base64.b64encode(png).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
        {"type": "text", "text": prompt},
    ]
    key = os.getenv("ANDROID_WORLD_VLM_KEY")
    response = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {key}"} if key else {},
        json={
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": 32,
        },
        timeout=(10, 120),
        allow_redirects=False,
    )
    if not 200 <= response.status_code < 300:
        raise requests.HTTPError(
            f"Unexpected HTTP {response.status_code}", response=response
        )
    choice = response.json()["choices"][0]
    # Some single-shot servers omit finish_reason.
    return choice["message"]["content"], choice.get("finish_reason", "stop")


def run_step(
    session: AndroidWorldSession,
    pixels: np.ndarray,
    goal: str,
    endpoint: str,
    model: str,
    output: Path,
    *,
    output_created: bool = False,
    normalized: bool = False,
) -> Transition:
    infer = partial(chat_completion, endpoint=endpoint, model=model)
    return run_visual_step(
        session,
        pixels,
        goal,
        infer,
        output,
        output_created=output_created,
        normalized=normalized,
    )


def run_visual_step(
    session: AndroidWorldSession,
    pixels: np.ndarray,
    goal: str,
    infer: Callable[[bytes, str], tuple[str, str | None]],
    output: Path,
    *,
    output_created: bool = False,
    normalized: bool = False,
) -> Transition:
    """Ask a backend for one decision and dispatch only a complete, valid click."""
    image = Image.fromarray(pixels)
    if not output_created:
        output.mkdir(parents=True)
    image.save(output / "before.png")
    units = (
        "Use normalized integer coordinates from 0 to 999 per axis, origin top left, width and height each scaled to 1000."
        if normalized
        else "Use integer pixel coordinates from the top left."
    )
    prompt = (
        f"Android task: {goal}. Pick the center of a visible item to tap next. "
        f"The only available action is click. Image size: {image.width} x "
        f"{image.height}. {units} "
        "Reply with just one JSON array [x, y] containing two integers. "
        "No Markdown or explanation."
    )
    reply, reason = infer((output / "before.png").read_bytes(), prompt)
    (output / "reply.txt").write_text(reply, encoding="utf-8")
    if reason != "stop":
        raise ValueError(f"Unexpected finish_reason: {reason}")
    action = parse_click(reply, image.size, normalized=normalized)
    transition = session.step(action)
    Image.fromarray(transition.next_observation.pixels).save(output / "after.png")
    if transition.action_error:
        raise RuntimeError(transition.action_error)
    return transition


def main() -> None:
    from android_world.env import env_launcher
    from android_world.task_evals.single.system import SystemWifiTurnOn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Full chat completions URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adb", required=True)
    parser.add_argument("--console-port", type=int, required=True)
    parser.add_argument("--grpc-port", type=int, required=True)
    parser.add_argument(
        "--normalized",
        action="store_true",
        help="Request and decode 0..999 coordinates on both axes",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    task = SystemWifiTurnOn(SystemWifiTurnOn.generate_random_params())
    env = env_launcher.load_and_setup_env(
        adb_path=args.adb, console_port=args.console_port, grpc_port=args.grpc_port
    )
    with AndroidWorldSession(env, task) as session:
        state = session.reset()
        if tuple(env.logical_screen_size) != state.pixels.shape[1::-1]:
            raise ValueError("Screenshot and device coordinates differ")
        run_step(
            session,
            state.pixels,
            task.goal,
            args.endpoint,
            args.model,
            args.output,
            output_created=True,
            normalized=args.normalized,
        )
        score = session.evaluate()
    print("score", score)


if __name__ == "__main__":
    main()
