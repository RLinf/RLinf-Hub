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


# Read only: AndroidWorld installs the Forwarder after the device is ready.
_READY = r"""
[ "$(getprop sys.boot_completed)" = 1 ] || { echo 'boot incomplete'; exit 1; }
service check accessibility | grep -q ': found' || { echo 'accessibility unavailable'; exit 1; }
ip route get 10.0.2.2 >/dev/null || { echo 'no host route'; exit 1; }
focus=$(dumpsys window | grep -m1 mCurrentFocus)
case "$focus" in
  *FallbackHome*|*Application\ Not\ Responding*|*ImmersiveModeConfirmation*) ;;
  *Window*/*) pidof system_server; exit $? ;;
esac
echo "waiting for app window: $focus"; exit 1
"""


def _wait_for_boot(
    adb: str, serial: str, timeout: int, process: subprocess.Popen | None
) -> None:
    deadline = time.monotonic() + timeout
    last = "device not ready"
    previous_pid = None
    while (remaining := deadline - time.monotonic()) > 0:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Emulator exited with code {process.returncode}")
        try:
            result = subprocess.run(
                [adb, "-s", serial, "shell", _READY],
                check=False,
                capture_output=True,
                text=True,
                timeout=min(15, remaining),
            )
            output = result.stdout.strip()
            if result.returncode == 0 and output.isdecimal():
                if previous_pid == output:
                    if process is not None and process.poll() is not None:
                        raise RuntimeError(
                            f"Emulator exited with code {process.returncode}"
                        )
                    if time.monotonic() >= deadline:
                        last = "final probe exceeded deadline"
                        break
                    return
                previous_pid = output
                last = "waiting for stable system_server"
            else:
                previous_pid = None
                last = output or result.stderr.strip() or "no system_server"

        except subprocess.TimeoutExpired:
            previous_pid = None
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
    avd_home: Path | None = None,
    snapshot: str | None = None,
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
                if snapshot is not None and os.name == "nt":
                    # Windows SO_REUSEADDR can bind over an active listener.
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                elif snapshot is not None:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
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
        ]
        if snapshot is None:
            command.append("-no-snapshot")
        elif snapshot in ("create", "restore") and avd_home is not None:
            command.extend(["-no-snapshot-save", "-no-snapshot-update-time"])
            command.extend(
                ["-no-snapshot-load"]
                if snapshot == "create"
                else ["-snapshot", "ready", "-force-snapshot-load"]
            )
        else:
            raise ValueError("Snapshot requires a private AVD")
        if software:
            command.extend(["-accel", "off", "-gpu", "swiftshader"])
        if software or snapshot == "create":
            command.append("-no-boot-anim")
        if avd_home is None:
            process = subprocess.Popen(command)
        else:
            process = subprocess.Popen(
                command, env={**os.environ, "ANDROID_AVD_HOME": str(avd_home.resolve())}
            )
    try:
        _wait_for_boot(adb, serial, timeout, process)
        yield adb
    finally:
        if process is not None and process.poll() is None:
            try:
                if avd_home is not None and os.name == "nt":
                    import psutil

                    # taskkill can return while QEMU still holds the AVD lock.
                    # Capture descendants before terminating their parent.
                    children = psutil.Process(process.pid).children(recursive=True)
                    subprocess.run(
                        ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                        check=True,
                        timeout=10,
                        capture_output=True,
                    )
                    _, alive = psutil.wait_procs(children, timeout=10)
                    if alive:
                        raise TimeoutError(
                            "Emulator children still own the private AVD"
                        )
            finally:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
