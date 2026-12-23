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

"""Recreate a powered-off AVD for each member of a serial comparison."""

import os
import random
import shutil
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import numpy as np

from .admission import digest, encode, file_digest
from .launcher import emulator
from .start_conditions import StartConditions
from .video import VideoSession


def _files(root: Path) -> dict[str, str]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Unexpected link in reset image")
        if path.is_file():
            files[str(path.relative_to(root))] = file_digest(path)
    return files


@lru_cache(maxsize=16)
def _system_digest(path: Path, stat: tuple[int, ...]) -> str:
    return file_digest(path)


def clone_image(source: Path, home: Path) -> dict:
    """Copy all writable state, hash the actual copy and check its backing files."""
    if source.suffix != ".avd" or not source.is_dir():
        raise ValueError("Expected an offline .avd directory")
    if any(source.glob("*.lock/")) or (source / "hardware-qemu.ini.lock").exists():
        raise RuntimeError("AVD must be powered off")
    dest = home / source.name
    shutil.copytree(source, dest, symlinks=True)
    files = _files(dest)
    if "userdata-qemu.img" not in files or not files.get("config.ini"):
        raise ValueError("Incomplete reset image")
    for image in dest.glob("*.qcow2"):
        with image.open("rb") as f:
            if f.read(4) != b"QFI\xfb":
                raise ValueError("Invalid QCOW image")
            f.seek(8)
            offset = int.from_bytes(f.read(8), "big")
            length = int.from_bytes(f.read(4), "big")
            if length:
                if length > 255:
                    raise ValueError("Unexpected backing file")
                f.seek(offset)
                name = f.read(length).decode()
                if Path(name).name != name or name not in files:
                    raise ValueError("Backing image must be local to clone")

    def setting(path, key):
        values = []
        for line in path.read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == key:
                values.append(value.strip())
        if len(values) != 1 or not values[0]:
            raise ValueError(f"Expected one nonempty {key} in {path}")
        return values[0]

    sdk_root = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
    if not sdk_root:
        raise RuntimeError("Missing Android SDK")
    sdk = Path(sdk_root)
    system = sdk / setting(dest / "config.ini", "image.sysdir.1")
    images = {}
    for name in ("system.img", "vendor.img", "ramdisk.img", "kernel-ranchu"):
        path = system / name
        st = path.stat()
        images[name] = _system_digest(
            path, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        )
    target = "target=" + setting(source.with_suffix(".ini"), "target")
    (home / source.with_suffix(".ini").name).write_text(
        f"avd.ini.encoding=UTF-8\npath={dest.resolve()}\n{target}\n"
    )
    return {"avd_sha256": digest(encode(files)), "system": images, "target": target}


def fingerprint(session: VideoSession, image: dict, seed: int, probe: Callable) -> str:
    """Require repeatable task-specific hidden state in addition to the cold image."""
    first = probe(session)
    if not isinstance(first, dict) or not first:
        raise ValueError("Missing task reset witness")
    initial = encode(first)
    if encode(probe(session)) != initial:
        raise ValueError("Conflicting task reset witnesses")
    task = session.task
    record = {
        "schema": 1,
        "image": image,
        "seed": seed,
        "task": type(task).__module__ + "." + type(task).__qualname__,
        "params": task.params,
        "goal": task.goal,
        "screen": tuple(session.env.logical_screen_size),
        "witness": first,
    }
    data = encode(record)
    (session.video.directory / "initial.json").write_bytes(data)
    return digest(data)


def preserve_adb_env(stack: ExitStack) -> None:
    """AndroidEnv removes these variables when constructing the ADB client."""
    for key in ("ANDROID_HOME", "ANDROID_ADB_SERVER_PORT"):
        if key in os.environ:
            stack.callback(os.environ.__setitem__, key, os.environ[key])


class PrivateSession(VideoSession):
    """Own the disposable emulator until recording and task cleanup finish."""

    requires_initial_file = True

    def __init__(
        self, env, task, directory, grpc_port, *, image, seed, probe, expected=None
    ):
        def witness(session):
            data = probe(session)
            if not isinstance(data, dict) or not data or "start_conditions" in data:
                raise ValueError("Invalid task reset witness")
            return {**data, "start_conditions": self.conditions.verify("witness")}

        def checked(session):
            actual = fingerprint(session, image, seed, witness)
            if expected is not None and actual != expected:
                raise ValueError("Restored task differs from snapshot parent")
            return actual

        super().__init__(
            env, task, directory=directory, grpc_port=grpc_port, fingerprint=checked
        )

    def verify_start(self):
        self.conditions.verify("request")

    def close(self) -> None:
        try:
            super().close()
        finally:
            self.resources.close()


class ColdVideoSession(PrivateSession):
    """Create a fresh task on a powered-off image."""

    def __init__(
        self,
        *,
        source: Path,
        task_factory: Callable,
        directory: Path,
        seed: int,
        probe: Callable,
        console_port: int,
        grpc_port: int,
        snapshot_home: Path | None = None,
    ):
        from importlib.metadata import distribution

        from android_env.components import adb_controller
        from android_world.env import env_launcher

        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Invalid environment seed")
        # An ADB retry below the session layer is invisible in the action log.
        package = distribution("android-env")
        controller = package.locate_file("android_env/components/adb_controller.py")
        if package.version != "1.2.3+rlinf.2" or not Path(
            adb_controller.__file__
        ).samefile(controller):
            raise RuntimeError(
                "Sampling requires the android-env 1.2.3+rlinf.2 patch in the README"
            )
        with ExitStack() as stack:
            preserve_adb_env(stack)
            stack.callback(random.setstate, random.getstate())
            stack.callback(np.random.set_state, np.random.get_state())
            random.seed(seed)
            np.random.seed(seed)
            home = snapshot_home or Path(
                stack.enter_context(tempfile.TemporaryDirectory(prefix="aw-clone-"))
            )
            image = clone_image(source, home)
            task = task_factory()
            ports = {"console_port": console_port, "grpc_port": grpc_port}
            adb = stack.enter_context(
                emulator(
                    avd=source.stem,
                    avd_home=home,
                    timeout=240,
                    snapshot="create" if snapshot_home else None,
                    **ports,
                )
            )
            env = env_launcher.load_and_setup_env(adb_path=adb, **ports)
            self.conditions = StartConditions(adb, console_port, self.log)

            super().__init__(
                env, task, directory, grpc_port, image=image, seed=seed, probe=probe
            )
            self.resources = stack.pop_all()

    def _initialize_task(self):
        self.conditions.prepare(self.env, self.task)
        super()._initialize_task()
        self.conditions.verify("initialized")
