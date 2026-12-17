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

"""Start a dedicated Android emulator or attach to a running one."""

import os
import shutil
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def _tool(name: str, directory: str) -> str:
    sdk = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
    root = Path(sdk) if sdk else Path.home() / "Android" / "Sdk"
    binary = shutil.which(name) or shutil.which(str(root / directory / name))
    if not binary:
        raise FileNotFoundError(f"Cannot find {name}. Set ANDROID_HOME or PATH.")
    return binary


def _wait_for_boot(
    adb: str, serial: str, timeout: int, process: subprocess.Popen | None
) -> None:
    deadline = time.monotonic() + timeout
    last = "device not ready"
    while (remaining := deadline - time.monotonic()) > 0:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Emulator exited with code {process.returncode}")
        try:
            result = subprocess.run(
                [adb, "-s", serial, "shell", "getprop", "sys.boot_completed"],
                check=False,
                capture_output=True,
                text=True,
                timeout=min(5, remaining),
            )
            if result.returncode == 0 and result.stdout.strip() == "1":
                return
            last = result.stderr.strip() or "boot incomplete"
        except subprocess.TimeoutExpired:
            last = "ADB timed out"
        time.sleep(max(0, min(1, deadline - time.monotonic())))
    raise TimeoutError(f"{serial} not ready after {timeout}s: {last}")


@contextmanager
def emulator(
    *,
    avd: str | None,
    console_port: int,
    grpc_port: int,
    timeout: int,
    software: bool = False,
) -> Iterator[str]:
    """Yield the ADB path after boot. Stop only a process launched here."""
    if not 5554 <= console_port <= 5682 or console_port % 2:
        raise ValueError("Expected an even console port in 5554..5682")
    if not 1 <= grpc_port <= 65535 or grpc_port in (console_port, console_port + 1):
        raise ValueError("Invalid gRPC port or collision with console/ADB")
    if timeout <= 0:
        raise ValueError("Boot timeout must be positive")
    if software and not avd:
        raise ValueError("--software requires --avd")
    adb = _tool("adb", "platform-tools")
    serial = f"emulator-{console_port}"
    process = None
    if avd is not None:
        binary = _tool("emulator", "emulator")
        for port in (console_port, console_port + 1, grpc_port):
            with socket.socket() as probe:
                try:
                    probe.bind(("127.0.0.1", port))
                except OSError as error:
                    raise RuntimeError(f"Cannot bind emulator port {port}") from error
        command = [
            binary,
            "-avd",
            avd,
            "-port",
            str(console_port),
            "-grpc",
            str(grpc_port),
            "-no-window",
            "-no-audio",
            "-no-snapshot",
        ]
        if software:
            command.extend(["-accel", "off", "-gpu", "swiftshader", "-no-boot-anim"])
        process = subprocess.Popen(command)
    try:
        _wait_for_boot(adb, serial, timeout, process)
        yield adb
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
