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

"""Subprocess client for the native LingBot-VA inference server.

The native LingBot-VA server needs Transformers 5.x (through its UMT5 text
encoder and the Diffusers Wan pipeline), while an RLinf environment pins
Transformers 4.x. The worker therefore runs in the interpreter that owns the
validated native stack and keeps the model loaded between requests. Requests
are length-prefixed pickled dicts over stdin/stdout; logs go to a file.
"""

from __future__ import annotations

import atexit
import pickle
import struct
import subprocess
from pathlib import Path
from typing import Any, Self

import numpy as np
from rlinf.utils.logging import get_logger

logger = get_logger()

_FRAME_MAGIC = b"LGV1"
_FRAME_HEADER = struct.Struct("<4sQ")
_REQUIRED_KEYS = ("python_executable", "repo_path", "model_root")


class NativeRuntimeError(RuntimeError):
    """Raised when the native worker exits or rejects a request."""


def _setting(section: Any, key: str, default: Any = None) -> Any:
    if section is None:
        return default
    if hasattr(section, "get"):
        value = section.get(key, default)
    else:
        value = getattr(section, key, default)
    return default if value is None else value


def _send_frame(stream: Any, payload: Any) -> None:
    data = pickle.dumps(payload, protocol=4)
    stream.write(_FRAME_HEADER.pack(_FRAME_MAGIC, len(data)))
    stream.write(data)
    stream.flush()


def _read_exact(stream: Any, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_frame(stream: Any) -> Any:
    header = _read_exact(stream, _FRAME_HEADER.size)
    if len(header) != _FRAME_HEADER.size:
        return None
    magic, length = _FRAME_HEADER.unpack(header)
    if magic != _FRAME_MAGIC or length > 1 << 31:
        return None
    data = _read_exact(stream, length)
    if len(data) != length:
        return None
    return pickle.loads(data)


class NativeLingbotVABackend:
    """Persistent LingBot-VA worker process for one episode at a time.

    The native VA_Server keeps one KV cache and one frame counter, so a
    backend instance serves a single environment and processes requests in
    order.
    """

    def __init__(
        self,
        *,
        python_executable: str,
        repo_path: str,
        model_root: str,
        config_name: str = "libero",
        save_root: str = "./runtime/lingbot_va",
        master_port: int = 29894,
        extra_site_paths: tuple[str, ...] = (),
        device_profile: str = "ascend",
        compat_patches: bool = True,
        worker_log: str | None = None,
        worker_script: str | None = None,
    ) -> None:
        self._python_executable = str(python_executable)
        self._repo_path = Path(repo_path).expanduser()
        self._model_root = Path(model_root).expanduser()
        self._config_name = str(config_name)
        self._save_root = Path(save_root).expanduser()
        self._master_port = int(master_port)
        self._extra_site_paths = tuple(str(path) for path in extra_site_paths)
        self._device_profile = str(device_profile)
        self._compat_patches = bool(compat_patches)
        if worker_script is None:
            worker_script = str(Path(__file__).with_name("native_worker.py"))
        self._worker_script = Path(worker_script).resolve()
        self._worker_log = (
            Path(worker_log).expanduser()
            if worker_log is not None
            else self._save_root / "native_worker.log"
        )
        for name, path, kind in (
            ("repo_path", self._repo_path, "directory"),
            ("model_root", self._model_root, "directory"),
            ("worker_script", self._worker_script, "file"),
        ):
            exists = path.is_dir() if kind == "directory" else path.is_file()
            if not exists:
                raise FileNotFoundError(
                    f"LingBot-VA worker {name} is not an existing {kind}: {path}"
                )
        self._process: subprocess.Popen[bytes] | None = None
        self._stderr_handle: Any = None
        self.info: dict[str, Any] = {}
        self._start()
        atexit.register(self.close)

    @classmethod
    def from_config(cls, model_cfg: Any) -> NativeLingbotVABackend:
        """Build the backend from the lingbotva model config section."""
        section = _setting(model_cfg, "lingbotva", None)
        if section is None:
            raise ValueError(
                "LingBot-VA requires a 'lingbotva' section in the model config."
            )
        missing = [key for key in _REQUIRED_KEYS if not _setting(section, key, None)]
        if missing:
            names = ", ".join(f"lingbotva.{key}" for key in missing)
            raise ValueError(f"LingBot-VA model config is missing: {names}.")
        extra = _setting(section, "extra_site_paths", None)
        return cls(
            python_executable=_setting(section, "python_executable"),
            repo_path=_setting(section, "repo_path"),
            model_root=_setting(section, "model_root"),
            config_name=_setting(section, "config_name", "libero"),
            save_root=_setting(section, "save_root", "./runtime/lingbot_va"),
            master_port=int(_setting(section, "master_port", 29894)),
            extra_site_paths=() if extra is None else tuple(extra),
            device_profile=_setting(section, "device_profile", "ascend"),
            compat_patches=bool(_setting(section, "compat_patches", True)),
            worker_log=_setting(section, "worker_log", None),
        )

    @property
    def pid(self) -> int | None:
        return None if self._process is None else self._process.pid

    def _worker_command(self) -> list[str]:
        command = [
            self._python_executable,
            str(self._worker_script),
            "--repo-path",
            str(self._repo_path),
            "--model-root",
            str(self._model_root),
            "--config-name",
            self._config_name,
            "--save-root",
            str(self._save_root),
            "--master-port",
            str(self._master_port),
            "--device-profile",
            self._device_profile,
        ]
        if not self._compat_patches:
            command.append("--no-compat-patches")
        for path in self._extra_site_paths:
            command.extend(["--extra-site-path", path])
        return command

    def _log_tail(self, max_lines: int = 20) -> str:
        try:
            lines = self._worker_log.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        except OSError:
            return ""
        return "\n".join(lines[-max_lines:])

    def _start(self) -> None:
        self._worker_log.parent.mkdir(parents=True, exist_ok=True)
        self._save_root.mkdir(parents=True, exist_ok=True)
        # The handle stays open for the worker lifetime and is closed in close().
        self._stderr_handle = open(self._worker_log, "ab")  # noqa: SIM115
        try:
            self._process = subprocess.Popen(
                self._worker_command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_handle,
            )
        except OSError as exc:
            self._stderr_handle.close()
            self._stderr_handle = None
            raise NativeRuntimeError(
                f"Unable to start the LingBot-VA native worker with "
                f"{self._python_executable!r}: {exc}"
            ) from exc
        ready = _recv_frame(self._process.stdout)
        if not isinstance(ready, dict) or not ready.get("ok"):
            self.close()
            raise NativeRuntimeError(
                "LingBot-VA native worker failed during startup. Log: "
                f"{self._worker_log}\n{self._log_tail()}"
            )
        self.info = ready
        logger.info(
            "LingBot-VA native worker ready (pid=%s, device=%s, load=%.2fs).",
            self._process.pid,
            ready.get("device"),
            float(ready.get("load_seconds", 0.0)),
        )

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._process is None or self._process.stdin is None:
            raise NativeRuntimeError("LingBot-VA native worker is not running.")
        try:
            _send_frame(self._process.stdin, payload)
            reply = _recv_frame(self._process.stdout)
            error: BaseException | None = None
        except (BrokenPipeError, OSError) as exc:
            reply = None
            error = exc
        if not isinstance(reply, dict):
            returncode = self._process.poll()
            self.close()
            detail = f" ({error})" if error is not None else ""
            raise NativeRuntimeError(
                f"LingBot-VA native worker stopped during {payload.get('op')!r}"
                f" (exit code {returncode}){detail}. Log: {self._worker_log}\n"
                f"{self._log_tail()}"
            )
        if not reply.get("ok"):
            raise NativeRuntimeError(
                f"LingBot-VA native worker rejected {payload.get('op')!r}: "
                f"{reply.get('error', '')}"
            )
        return reply

    def reset(self, prompt: str, seed: int | None = None) -> None:
        """Reset the native server for a new episode."""
        if not prompt:
            raise ValueError("LingBot-VA reset requires a non-empty prompt.")
        self._request({"op": "reset", "prompt": str(prompt), "seed": seed})

    def action_generation(self, obs: dict[str, np.ndarray], prompt: str) -> np.ndarray:
        """Generate one native action chunk for the current chunk position."""
        reply = self._request(
            {"op": "action_generation", "obs": obs, "prompt": str(prompt)}
        )
        action = reply.get("action")
        if not isinstance(action, np.ndarray):
            raise NativeRuntimeError(
                f"Native action_generation returned {type(action).__name__} instead "
                "of a numpy array."
            )
        return action

    def kv_update(self, frames: list[dict[str, np.ndarray]], state: np.ndarray) -> None:
        """Append the executed chunk's key frames to the native KV cache."""
        if not frames:
            raise ValueError("LingBot-VA kv_update requires at least one frame.")
        payload_state = np.ascontiguousarray(np.asarray(state, dtype=np.float32))
        self._request(
            {"op": "kv_update", "frames": list(frames), "state": payload_state}
        )

    def stats(self) -> dict[str, int]:
        """Return worker device and host memory statistics in bytes."""
        reply = self._request({"op": "stats"})
        stats = reply.get("stats")
        if not isinstance(stats, dict):
            raise NativeRuntimeError(
                f"Native stats returned {type(stats).__name__} instead of a dict."
            )
        return stats

    def close(self) -> None:
        """Stop the worker process and release its log handle."""
        process = self._process
        self._process = None
        if process is not None:
            try:
                if process.poll() is None and process.stdin is not None:
                    try:
                        _send_frame(process.stdin, {"op": "close"})
                    except (BrokenPipeError, OSError):
                        pass
            finally:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
                for stream in (process.stdin, process.stdout):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
        if self._stderr_handle is not None:
            self._stderr_handle.close()
            self._stderr_handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
