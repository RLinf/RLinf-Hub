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

import asyncio
import logging
import os
import time
import uuid

import msgspec
from aiohttp import ClientError, ClientSession, ClientTimeout, web
from rlinf.workers.agent.agent_loop import GroupDiscarded, MultiAgentLoopWorker
from transformers import AutoProcessor

from .render import delta, parse_reply

EPISODE_TIMEOUT_S = 2400


class FastRuaAgentLoopWorker(MultiAgentLoopWorker):
    """One harness episode per trajectory; each harness request is one multimodal generate on its session."""

    def __init__(self, cfg, placement):
        super().__init__(cfg, placement)
        a = cfg.agentloop
        self.episode_url = str(a.episode_url).rstrip("/")
        self.shim_port = (
            int(a.shim_port) + self._rank
        )  # one agent-loop worker per rollout replica, same host
        self.max_new = int(a.max_new_tokens)
        self.seq_length = int(cfg.runner.seq_length)
        self.settings = dict(a.episode_settings)
        self.mm_processor = AutoProcessor.from_pretrained(
            cfg.rollout.model.model_path, trust_remote_code=True
        )
        self.im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.trajs: dict[str, dict] = {}
        self._shim = None
        self._shim_lock = asyncio.Lock()
        self.seen_versions = set()

    def render(self, messages, tools=None, gen=True) -> str:
        return self.mm_processor.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=gen,
            enable_thinking=False,
        )

    async def _ensure_shim(self):
        async with self._shim_lock:
            if self._shim is None:
                app = web.Application(client_max_size=512 * 1024 * 1024)
                app.router.add_post("/t/{key}/v1/chat/completions", self._chat)
                runner = web.AppRunner(app)
                await runner.setup()
                await web.TCPSite(runner, "127.0.0.1", self.shim_port).start()
                self._shim = runner

    async def _chat(self, request):
        st = self.trajs.get(request.match_info["key"])
        if st is None:
            return web.json_response({"error": "unknown trajectory"}, status=404)
        body = msgspec.json.decode(await request.read())
        turn = st["turn"]
        try:
            text, images = delta(
                self.render,
                st["prev_messages"],
                st["last_out"],
                self.im_end,
                body["messages"],
                body.get("tools"),
            )
        except ValueError as e:
            st["error"] = f"turn {turn}: {e}"
            return web.json_response({"error": st["error"]}, status=500)
        sampling = {"max_new_tokens": self.max_new, "temperature": 1.0, "top_p": 1.0}
        delta_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        try:
            resp = await self.session_proxy.generate_multimodal(
                st["group_id"],
                st["session_id"],
                text=text,
                image_data=images or None,
                sampling_params=sampling,
                input_ids=delta_ids,
            )
        except Exception as e:
            st["error"] = f"turn {turn}: generate {type(e).__name__}: {e}"[:500]
            return web.json_response({"error": st["error"]}, status=500)
        out_ids = list(resp.get("output_ids") or [])
        raw = self.tokenizer.decode(out_ids, skip_special_tokens=False)
        content, calls = parse_reply(raw, body.get("tools"))
        prompt_tokens = resp.get(
            "prompt_tokens", (resp.get("meta_info") or {}).get("prompt_tokens")
        )
        version = int(resp["weight_version"])
        if version not in self.seen_versions:
            self.seen_versions.add(version)
            with open(
                os.path.join(os.environ["RUA_OUTPUT"], f"versions.{os.getpid()}.jsonl"),
                "ab",
            ) as f:
                event = {"version": version, "group": st["group_id"], "turn": turn}
                f.write(msgspec.json.encode(event) + b"\n")
        reply = {"role": "assistant", "content": content}
        if calls:
            reply["tool_calls"] = calls
        st.update(
            turn=turn + 1,
            last_out=out_ids,
            prev_messages=body["messages"],
            context=int(prompt_tokens or 0) + len(out_ids),
        )
        finish = (
            "tool_calls"
            if calls
            else ("length" if len(out_ids) >= self.max_new else "stop")
        )
        prompt_tokens = int(prompt_tokens or 0)
        return web.json_response(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model"),
                "choices": [{"index": 0, "message": reply, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": len(out_ids),
                    "total_tokens": prompt_tokens + len(out_ids),
                },
            }
        )

    async def run_session_trajectory(self, binding, input_ids, answer):
        spec = str(answer[0] if isinstance(answer, (list, tuple)) else answer)
        task, seed = spec.rsplit(":", 1)
        await self._ensure_shim()
        key = f"{binding.group_id}-{binding.traj_index}"
        st = {
            "group_id": binding.group_id,
            "traj_index": binding.traj_index,
            "session_id": binding.session_id,
            "task": task,
            "seed": int(seed),
            "turn": 0,
            "last_out": None,
            "prev_messages": None,
            "error": None,
        }
        self.trajs[key] = st
        payload = {
            "task": task,
            "seed": int(seed),
            "settings": self.settings,
            "api_base": f"http://127.0.0.1:{self.shim_port}/t/{key}/v1",
        }
        try:
            async with ClientSession(
                timeout=ClientTimeout(total=EPISODE_TIMEOUT_S)
            ) as client:
                async with client.post(
                    self.episode_url + "/episode", json=payload
                ) as response:
                    response.raise_for_status()
                    r = await response.json()
                    if type(r.get("success")) is not bool:
                        raise ValueError("missing LIBERO verdict")
        except (ClientError, TimeoutError, ValueError) as exc:
            raise GroupDiscarded(f"episode_service_{binding.group_id}") from exc
        finally:
            self.trajs.pop(key, None)
        n = st["turn"]
        if st["error"] or n == 0:
            logging.getLogger(__name__).warning(
                "episode %s: %s", key, st["error"] or "no turns"
            )
            raise GroupDiscarded(f"generation_{binding.group_id}")
        if st.get("context", 0) > self.seq_length:
            # the actor pads every row to runner.seq_length and fails on a longer one
            raise GroupDiscarded(
                f"trajectory {key} ({spec}): over_length {st['context']} > {self.seq_length}"
            )
        reward = 1.0 if r["success"] else 0.0
        close_fields = {
            "is_end": {t: t == n - 1 for t in range(n)},
        }
        return None, close_fields, reward
