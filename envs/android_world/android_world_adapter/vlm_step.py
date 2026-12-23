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
import secrets
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import requests
from android_world.env.json_action import JSONAction
from PIL import Image

from android_world_adapter import AndroidWorldSession, Transition
from android_world_adapter.admission import input_record, protocol
from android_world_adapter.sampling import (
    Action,
    InferenceBackend,
    ModelOutput,
    decode_action,
    validate_dispatch_state,
)


def parse_click(
    reply: str, size: tuple[int, int], *, normalized: bool = False
) -> JSONAction:
    action, encoding = decode_action(ModelOutput(reply), size, normalized=normalized)
    if encoding not in ("click", "fenced_click"):
        raise ValueError("Expected one [x, y] pixel pair")
    return action.to_android_world()


@dataclass(frozen=True)
class SGLangBackend:
    """Call a running SGLang Chat server with a current PNG and optional visual history."""

    model: str
    endpoint: str = "http://127.0.0.1:30000/v1/chat/completions"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 32
    allow_missing_finish_reason: bool = False
    response_schema: dict | None = None
    trace_recipe: dict | None = None

    def with_schema(self, schema: dict) -> "SGLangBackend":
        """Keep the shared client unchanged across devices and task groups."""
        return replace(self, response_schema=schema, allow_missing_finish_reason=False)

    def __call__(self, png: bytes, prompt: str) -> ModelOutput:
        return self.infer_with_history(png, prompt, ())

    def infer_with_history(
        self, png: bytes, prompt: str, history: tuple[tuple[bytes, Action], ...]
    ) -> ModelOutput:
        """Interleave past screenshots and executed actions, oldest first."""

        def image(data: bytes) -> dict:
            encoded = base64.b64encode(data).decode("ascii")
            return {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            }

        content = []
        for frame, action in history:
            content.append(image(frame))
            content.append(
                {
                    "type": "text",
                    "text": "Action taken on the preceding screen (pixels): "
                    + json.dumps(action.as_dict()),
                }
            )
        content.append(image(png))
        content.append(
            {"type": "text", "text": "Current screen. " + prompt if history else prompt}
        )
        key = os.getenv("ANDROID_WORLD_VLM_KEY")
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if self.response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "android_action",
                    "schema": self.response_schema,
                },
            }
        if self.trace_recipe is not None:
            if (
                not self.response_schema
                or not self.temperature > 0
                or not 0 < self.top_p < 1
            ):
                raise ValueError(
                    "Traced sampling needs a schema, temperature and top-p"
                )
            payload.update(
                rid="aw_" + uuid.uuid4().hex,
                seed=secrets.randbits(31),
                logprobs=True,
                top_k=-1,
                min_p=0.0,
                repetition_penalty=1.0,
            )
        response = requests.post(
            self.endpoint,
            headers={"Authorization": f"Bearer {key}"} if key else {},
            json=payload,
            timeout=(10, 120),
            allow_redirects=False,
        )
        if not 200 <= response.status_code < 300:
            raise requests.HTTPError(
                f"Unexpected HTTP {response.status_code}", response=response
            )
        body = response.json()
        (choice,) = body["choices"]
        # Only the legacy single-step CLI accepts an omitted finish reason.
        default_reason = "stop" if self.allow_missing_finish_reason else None
        if self.trace_recipe is not None:
            verify_trace(
                payload, body, input_record(png, prompt, history), self.trace_recipe
            )
        return ModelOutput(
            choice["message"]["content"],
            choice.get("finish_reason", default_reason),
            body.get("id"),
            body.get("training_trace") if self.trace_recipe is not None else None,
        )


def verify_trace(payload: dict, body: dict, inputs: dict, recipe: dict) -> None:
    """Reject a missing, stale or cross-policy worker trace before any device input."""
    trace = body.get("training_trace")
    text = body["choices"][0]["message"]["content"]
    if (
        body.get("id") != payload["rid"]
        or not isinstance(text, str)
        or protocol(trace, body.get("id"), text, inputs) is None
        or trace["seed"] != payload["seed"]
        or any(
            trace.get(key) != recipe.get(key)
            for key in ("policy", "processor", "tokenizer", "template")
        )
    ):
        raise ValueError("Invalid worker trace or snapshot")
    processor_ids = trace.get("processor_ids")
    logprobs = body["choices"][0].get("logprobs")
    reports = logprobs.get("content") if isinstance(logprobs, dict) else None
    if (
        not isinstance(processor_ids, list)
        or len(processor_ids) != len(trace["input_ids"])
        or not all(type(token) is int and token >= 0 for token in processor_ids)
        or trace["loss_mask"] != [1] * len(trace["output_ids"])
        or not isinstance(reports, list)
        or not all(isinstance(entry, dict) for entry in reports)
        or [entry.get("logprob") for entry in reports] != trace["logprobs"]
    ):
        raise ValueError("Incomplete processor IDs or inconsistent behavior logprobs")
    cfg = json.loads(trace["decoding"])
    if (
        cfg["engine"] != "sglang-tp2-pytorch-seeded-v1"
        or cfg["distribution"] != "grammar_temperature_top_p_renormalized"
        or cfg["temperature"] != payload["temperature"]
        or cfg["top_p"] != payload["top_p"]
        or cfg["max_new_tokens"] != payload["max_tokens"]
        or cfg["min_p"] != 0
        or cfg["top_k"] not in (-1, 1 << 30)
        or cfg["repetition_penalty"] != 1
        or cfg["frequency_penalty"] != 0
        or cfg["presence_penalty"] != 0
        or cfg["ignore_eos"]
        or json.loads(cfg["json_schema"])
        != payload["response_format"]["json_schema"]["schema"]
        or body["usage"]["completion_tokens"] != len(trace["output_ids"])
        or body["usage"]["prompt_tokens"] != len(trace["input_ids"])
    ):
        raise ValueError("Decoding configuration or token counts changed")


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
    infer = SGLangBackend(
        model=model, endpoint=endpoint, allow_missing_finish_reason=True
    )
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
    infer: InferenceBackend,
    output: Path,
    *,
    output_created: bool = False,
    normalized: bool = False,
) -> Transition:
    """Ask a backend for one decision and dispatch only a complete, valid click."""
    state = session.reset()
    if not np.array_equal(state.pixels, pixels):
        raise ValueError("Inference image does not match the session observation")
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
    model_output = infer((output / "before.png").read_bytes(), prompt)
    reply, reason = model_output.text, model_output.finish_reason
    (output / "reply.txt").write_text(reply, encoding="utf-8")
    if reason != "stop":
        raise ValueError(f"Unexpected finish_reason: {reason}")
    action, _ = decode_action(model_output, image.size, normalized=normalized)
    action = action.to_android_world()
    validate_dispatch_state(session, image.size, expected=state)
    transition = session.step(action)
    Image.fromarray(transition.next_observation.pixels).save(output / "after.png")
    if transition.action_error:
        raise RuntimeError(transition.action_error)
    return transition


def main() -> None:
    from android_world.env import env_launcher
    from android_world.task_evals.single.system import SystemWifiTurnOn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint", default=SGLangBackend.endpoint, help="Full chat completions URL"
    )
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
