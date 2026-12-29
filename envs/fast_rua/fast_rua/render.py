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
import re
import uuid

TOOL_CALL = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S
)
PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
PLACEHOLDER = [{"role": "user", "content": "."}]


def parse_reply(raw: str, tools: list) -> tuple[str, list]:
    """qwen3_xml tool calls -> (content, OpenAI tool_calls with JSON string arguments)."""
    for end in ("<|im_end|>", "<|endoftext|>"):
        raw = raw.replace(end, "")
    types = {
        t["function"]["name"]: {
            k: v.get("type")
            for k, v in t["function"]["parameters"]["properties"].items()
        }
        for t in tools or []
    }
    calls = []
    for name, body in TOOL_CALL.findall(raw):
        args = {}
        for key, value in PARAM.findall(body):
            if types.get(name, {}).get(key, "string") != "string":
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
            args[key] = value
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:16]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
    content = raw.split("<tool_call>", 1)[0]
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    return content, calls


def template_messages(messages: list) -> tuple[list, list]:
    """OpenAI messages -> chat-template messages with image slots, and the image data URIs in order."""
    out, images = [], []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if p.get("type") == "image_url":
                    parts.append({"type": "image"})
                    images.append(p["image_url"]["url"])
                elif p.get("type") == "text":
                    parts.append({"type": "text", "text": p["text"]})
            content = parts
        msg = {"role": m["role"], "content": content if content is not None else ""}
        if m.get("tool_calls"):
            msg["tool_calls"] = [
                {
                    "type": "function",
                    "id": c.get("id"),
                    "function": {
                        "name": c["function"]["name"],
                        "arguments": json.loads(c["function"]["arguments"] or "{}"),
                    },
                }
                for c in m["tool_calls"]
            ]
        if m.get("tool_call_id"):
            msg["tool_call_id"] = m["tool_call_id"]
        out.append(msg)
    return out, images


def delta(render, prev_messages, last_out, im_end, messages, tools) -> tuple[str, list]:
    """The text to append for this request and its pictures; prev_messages is None on the first request.

    render(messages, tools=None, gen=True) is the processor's chat template without tokenizing."""
    if prev_messages is None:
        msgs, images = template_messages(messages)
        return render(msgs, tools), images
    n = len(prev_messages)
    if messages[:n] != prev_messages:
        raise ValueError("history_changed")
    if len(messages) <= n + 1 or messages[n].get("role") != "assistant":
        raise ValueError("no_reply_or_no_new_message")
    msgs, images = template_messages(messages[n + 1 :])
    head = render(PLACEHOLDER, gen=False)
    full = render(PLACEHOLDER + msgs)
    if not full.startswith(head):
        raise ValueError("placeholder_prefix")
    sep = "\n" if last_out and last_out[-1] == im_end else "<|im_end|>\n"
    return sep + full[len(head) :], images
