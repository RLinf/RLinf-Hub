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

"""Native LingBot-VA inference worker.

Run this file with the interpreter that owns the validated LingBot-VA stack
(Torch 2.13 with torch_npu, Transformers 5.x, Diffusers 0.42.x, NumPy 2.x on
Ascend 950DT). It loads the upstream VA_Server once and then serves the
protocol used by lingbot_va.backend.NativeLingbotVABackend:

reset
    Drop the episode cache and encode the prompt.
action_generation
    Run one diffusion chunk at the current frame position.
kv_update
    Append the executed chunk's key frames and action chunk to the KV cache.

Frames are 8-byte little-endian length-prefixed pickles. The protocol uses
file descriptor 1; everything the upstream code prints is redirected to
stderr so it cannot corrupt the protocol stream.
"""

from __future__ import annotations

import argparse
import importlib
import os
import pickle
import struct
import sys
import time
import traceback
import types
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

_MAGIC = b"LGV1"
_HEADER = struct.Struct("<4sQ")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-path", required=True)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--config-name", default="libero")
    parser.add_argument("--save-root", default="./runtime/lingbot_va")
    parser.add_argument("--master-port", type=int, default=29894)
    parser.add_argument(
        "--device-profile", choices=("ascend", "none"), default="ascend"
    )
    parser.add_argument(
        "--compat-patches", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--extra-site-path", action="append", default=[])
    return parser.parse_args(argv)


def _read_exact(stream, size):
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv(stream):
    header = _read_exact(stream, _HEADER.size)
    if len(header) != _HEADER.size:
        return None
    magic, length = _HEADER.unpack(header)
    if magic != _MAGIC or length > 1 << 31:
        return None
    data = _read_exact(stream, length)
    if len(data) != length:
        return None
    return pickle.loads(data)


def _send(stream, payload):
    data = pickle.dumps(payload, protocol=4)
    stream.write(_HEADER.pack(_MAGIC, len(data)))
    stream.write(data)
    stream.flush()


def _load_runtime(args):
    """Load the upstream LingBot-VA server with the configured device overlays."""
    import numpy as np
    import torch
    import torch_npu
    import transformers

    if args.compat_patches:

        def _eager_umt5(cls, *positional, **keyword):
            keyword.setdefault("attn_implementation", "eager")
            return _original_umt5(cls, *positional, **keyword)

        _original_umt5 = transformers.UMT5EncoderModel.from_pretrained.__func__
        transformers.UMT5EncoderModel.from_pretrained = classmethod(_eager_umt5)

    import wan_va_server as server

    if server.VA_CONFIGS[args.config_name].enable_offload:
        raise RuntimeError(
            "LingBot-VA worker requires all core components on the accelerator; "
            f"VA_CONFIGS[{args.config_name!r}].enable_offload must be False."
        )

    if args.device_profile == "ascend":
        from lingbot_va.ascend import (
            cann_fusion_patch,
            constant_cache_patch,
            npu_inference_patch,
        )

        npu_inference_patch.install(server)
        constant_cache_patch.install(server)

    module = importlib.import_module(
        server.load_transformer.__module__.rsplit(".", 1)[0] + ".model"
    )
    if args.compat_patches:

        def _freqs_base(self, dim):
            positions = torch.arange(0, dim, 2, dtype=torch.float64, device="cpu")[
                : (dim // 2)
            ]
            return 1.0 / (self.theta ** (positions / dim))

        def _precompute_freqs_base(self):
            return (
                _freqs_base(self, self.f_dim),
                _freqs_base(self, self.h_dim),
                _freqs_base(self, self.w_dim),
            )

        module.WanRotaryPosEmbed._precompute_freqs_base = _precompute_freqs_base

    if args.device_profile == "ascend":
        cann_fusion_patch.install(module, rms=False, rope=True, attention=True)

    from distributed.util import init_distributed

    init_distributed(1, 0, 0)
    config = server.VA_CONFIGS[args.config_name]
    config.rank = 0
    config.local_rank = 0
    config.world_size = 1
    config.save_root = str(args.save_root)
    started = time.perf_counter()
    model = server.VA_Server(config)
    load_seconds = time.perf_counter() - started

    if args.compat_patches:
        import torch.nn.functional as F
        from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm

        def _legacy_wan_rms_norm_forward(self, x):
            return (
                F.normalize(x, dim=(1 if self.channel_first else -1))
                * self.scale
                * self.gamma
                + self.bias
            )

        def _legacy_attention_rms_norm_forward(self, x):
            eps = self.eps if self.eps is not None else torch.finfo(x.dtype).eps
            x_fp32 = x.float()
            normalized = x_fp32 * torch.rsqrt(
                x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps
            )
            if self.weight is not None:
                normalized = normalized * self.weight.float()
            return normalized.to(x.dtype)

        for submodule in model.vae.modules():
            if isinstance(submodule, WanRMS_norm):
                submodule.forward = types.MethodType(
                    _legacy_wan_rms_norm_forward, submodule
                )
        for submodule in model.transformer.modules():
            if isinstance(submodule, torch.nn.RMSNorm):
                submodule.forward = types.MethodType(
                    _legacy_attention_rms_norm_forward, submodule
                )

    info = {
        "ok": True,
        "event": "ready",
        "pid": os.getpid(),
        "load_seconds": load_seconds,
        "device": torch.npu.get_device_name(0) if torch.npu.is_available() else "cpu",
        "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_npu": getattr(torch_npu, "__version__", None),
        "transformers": transformers.__version__,
        "diffusers": getattr(importlib.import_module("diffusers"), "__version__", None),
        "numpy": np.__version__,
        "device_profile": args.device_profile,
        "compat_patches": bool(args.compat_patches),
        "config_name": args.config_name,
        "model_root": str(args.model_root),
        "repo_path": str(args.repo_path),
        "save_root": str(args.save_root),
    }
    return server, model, info


def _memory_stats(torch):
    """Return worker device and host memory statistics in bytes."""
    stats = {"pid": os.getpid()}
    try:
        for name in (
            "memory_allocated",
            "max_memory_allocated",
            "memory_reserved",
            "max_memory_reserved",
        ):
            reader = getattr(torch.npu, name, None)
            if callable(reader):
                stats[name] = int(reader())
    except Exception:  # noqa: BLE001
        stats["npu_stats_error"] = traceback.format_exc()
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                stats[key] = int(value.strip().split()[0]) * 1024
    except (OSError, ValueError):
        pass
    return stats


def _serve(model, input_stream, output_stream):
    import numpy as np
    import torch

    while True:
        request = _recv(input_stream)
        if request is None:
            break
        op = request.get("op")
        try:
            if op == "close":
                _send(output_stream, {"ok": True})
                break
            if op == "reset":
                seed = request.get("seed")
                if seed is not None:
                    seed = int(seed)
                    torch.manual_seed(seed)
                    torch.npu.manual_seed_all(seed)
                    np.random.seed(seed)
                response = model.infer({"reset": True, "prompt": request["prompt"]})
                reply = {
                    "ok": True,
                    "response_keys": sorted(str(key) for key in (response or {})),
                }
            elif op == "action_generation":
                outcome = model.infer(
                    {"obs": request["obs"], "prompt": request["prompt"]}
                )
                reply = {"ok": True, "action": np.asarray(outcome["action"])}
            elif op == "kv_update":
                model.infer(
                    {
                        "obs": list(request["frames"]),
                        "compute_kv_cache": True,
                        "imagine": False,
                        "state": np.ascontiguousarray(
                            request["state"], dtype=np.float32
                        ),
                    }
                )
                reply = {"ok": True}
            elif op == "stats":
                reply = {"ok": True, "stats": _memory_stats(torch)}
            else:
                raise ValueError(f"Unknown LingBot-VA worker op {op!r}.")
        except Exception:  # noqa: BLE001
            reply = {"ok": False, "error": traceback.format_exc()}
        _send(output_stream, reply)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(args.master_port)
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ["LINGBOT_VA_MODEL_ROOT"] = str(args.model_root)
    for path in args.extra_site_path:
        sys.path.insert(0, str(path))
    repo_root = Path(args.repo_path)
    for path in (repo_root / "wan_va", repo_root):
        sys.path.insert(0, str(path))

    protocol_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    protocol_in = sys.stdin.buffer

    try:
        _, model, info = _load_runtime(args)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        _send(protocol_out, {"ok": False, "error": traceback.format_exc()})
        return 1
    _send(protocol_out, info)
    _serve(model, protocol_in, protocol_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
