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

"""Serial, disposable branches of a single initialized AndroidWorld task."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from time import monotonic as now

import grpc
import numpy as np
from android_env.components import adb_call_parser, adb_controller, config_classes
from android_env.components.a11y.a11y_servicer import A11yServicer
from android_env.proto import emulator_controller_pb2 as pb
from android_env.proto import emulator_controller_pb2_grpc as rpc
from android_env.proto.a11y import a11y_pb2_grpc
from android_world.env import interface, representation_utils

from .admission import digest, encode
from .cold_start import ColdVideoSession, _files, fingerprint
from .launcher import _tool, emulator
from .start_conditions import StartConditions
from .video import VideoSession


def adb(port, *args):
    return subprocess.check_output(
        [_tool("adb", "platform-tools"), "-s", f"emulator-{port}", *args],
        timeout=90,
        text=True,
    ).strip()


def boot(port):
    return str(uuid.UUID(adb(port, "shell", "cat /proc/sys/kernel/random/boot_id")))


class Attached:
    """Attach to the running guest without resetting the device or its task."""

    execute_action = interface.AsyncAndroidEnv.execute_action

    def __init__(self, port, grpc_port):
        self.port = port
        self.controller = self
        binary = _tool("adb", "platform-tools")
        with ExitStack() as restore:
            for key in ("ANDROID_HOME", "ANDROID_ADB_SERVER_PORT"):
                if key in os.environ:
                    restore.callback(os.environ.__setitem__, key, os.environ[key])
            controller = adb_controller.AdbController(
                config_classes.AdbControllerConfig(
                    adb_path=binary, device_name=f"emulator-{port}"
                )
            )
        self.execute_adb_call = adb_call_parser.AdbCallParser(controller).parse
        # Android reports the override last when one is configured.
        size = adb(port, "shell", "wm size").split()
        if not size or size[-1].count("x") != 1:
            raise ValueError("Missing or invalid Android display size")
        self.logical_screen_size = tuple(int(n) for n in size[-1].split("x"))
        self.service = A11yServicer(latest_forest_only=True)
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.server = grpc.server(self.pool)
        a11y_pb2_grpc.add_A11yServiceServicer_to_server(self.service, self.server)
        self.endpoint = self.server.add_secure_port(
            "127.0.0.1:0", grpc.local_server_credentials()
        )
        self.service.resume()
        self.server.start()
        self.channel = grpc.insecure_channel(
            f"127.0.0.1:{grpc_port}",
            options=[("grpc.max_receive_message_length", 32 << 20)],
        )
        self.stub = rpc.EmulatorControllerStub(self.channel)

    def connect(self):
        return adb(
            self.port,
            "shell",
            f"am broadcast -a accessibility_forwarder.intent.action.SET_GRPC --ei port {self.endpoint} -n com.google.androidenv.accessibilityforwarder/com.google.androidenv.accessibilityforwarder.FlagsBroadcastReceiver",
        )

    def get_state(self, wait_to_stabilize=False):
        self.service.gather_forests()
        start = now()
        msg = self.stub.getScreenshot(
            pb.ImageFormat(format=pb.ImageFormat.RGBA8888), timeout=6
        )
        pixels = np.frombuffer(msg.image, dtype=np.uint8).reshape(
            msg.format.height, msg.format.width, 4
        )[:, :, :3]
        while now() - start < 6:
            batch = self.service.gather_forests()
            if batch and batch[-1].windows:
                forest = batch[-1]
                return interface.State(
                    pixels=pixels,
                    forest=forest,
                    ui_elements=representation_utils.forest_to_ui_elements(
                        forest, exclude_invisible_elements=True
                    ),
                )
            time.sleep(0.025)
        raise RuntimeError("No new accessible windows after attach")

    def close(self):
        if self.channel is None:
            return
        self.channel.close()
        self.channel = None
        self.server.stop(0).wait(3)
        self.pool.shutdown()


class Snapshot:
    """Create one parent and seal its disks after the emulator has exited."""

    def __init__(self, home, parent, policy, **options):
        self.home = home
        self.options = options
        self.port = options["console_port"]
        self.avd = options["source"].name
        self.probe = options["probe"]
        with ColdVideoSession(snapshot_home=home, directory=parent, **options) as s:
            s.reset(require_fresh=True)
            s.select_frame(tuple(s.env.logical_screen_size), None, policy)
            self.initial = s.fingerprint(s)
            if s.evaluate() != 0:
                raise ValueError("Expected unsolved snapshot")
            s.verify_start()
            self.baseline = s.conditions.baseline.copy()
            self.target = s.conditions.target
            self.task = deepcopy(s.task)
            self.boot = boot(self.port)
            self.epoch = int(adb(self.port, "shell", "date +%s"))
            adb(self.port, "emu", "avd", "snapshot", "save", "ready")
            if "ready" not in adb(self.port, "emu", "avd", "snapshot", "list"):
                raise RuntimeError("Failed to save snapshot")
        if not (home / self.avd / "snapshots/ready/snapshot.pb").is_file():
            raise RuntimeError("Missing snapshot")
        self.identity = digest(encode(_files(home)))
        self.image = {
            "snapshot_sha256": self.identity,
            "parent": self.initial,
            "boot": self.boot,
        }
        record = json.loads((parent / "initial.json").read_bytes())
        if digest(encode(record)) != self.initial:
            raise ValueError("Invalid parent evidence")
        self.expected = digest(encode({**record, "image": self.image}))
        (parent / "snapshot.json").write_bytes(encode(self.image))

    def clone(self, dest):
        if sys.platform == "darwin":
            subprocess.run(["cp", "-cR", str(self.home), str(dest)], check=True)
        else:
            shutil.copytree(self.home, dest)
        if digest(encode(_files(dest))) != self.identity:
            raise RuntimeError("Snapshot integrity mismatch")
        for path in [
            dest / Path(self.avd).with_suffix(".ini"),
            dest / self.avd / "hardware-qemu.ini",
            dest / self.avd / "snapshots/ready/hardware.ini",
        ]:
            path.write_text(path.read_text().replace(str(self.home), str(dest)))


class Branch(VideoSession):
    """A private restored disk and task copy, discarded without saving changes."""

    requires_initial_file = True

    def __init__(self, parent, directory):
        self.resources = ExitStack()
        port = parent.port
        grpc_port = parent.options["grpc_port"]
        try:
            home = (
                Path(self.resources.enter_context(tempfile.TemporaryDirectory()))
                / "avd"
            )
            parent.clone(home)
            binary = self.resources.enter_context(
                emulator(
                    avd=Path(parent.avd).stem,
                    avd_home=home,
                    console_port=port,
                    grpc_port=grpc_port,
                    timeout=90,
                    snapshot="restore",
                )
            )
            if boot(port) != parent.boot:
                raise RuntimeError("Unexpected cold boot")
            begin = now()
            stamp = int(adb(port, "shell", "date +%s"))
            anchor = (begin, now(), stamp)
            if not parent.epoch <= stamp < parent.target + 60:
                raise ValueError("Invalid restored clock")
            env = Attached(port, grpc_port)
            self.resources.callback(env.close)
            env.connect()
            self.conditions = StartConditions(binary, port, self.log)
            self.conditions.baseline = parent.baseline.copy()
            self.conditions.target = parent.target
            self.conditions.anchor = anchor

            def checked(session):
                def witness(s):
                    return {
                        **parent.probe(s),
                        "start_conditions": self.conditions.verify("witness"),
                    }

                seed = parent.options["seed"]
                actual = fingerprint(session, parent.image, seed, witness)
                if actual != parent.expected:
                    raise ValueError("Restored task differs from snapshot parent")
                return actual

            super().__init__(
                env,
                deepcopy(parent.task),
                directory=directory,
                grpc_port=grpc_port,
                fingerprint=checked,
            )
        except BaseException:
            self.resources.close()
            raise

    def verify_start(self):
        self.conditions.verify("request")

    def reset(self, *, require_fresh=False):
        if self._state is not None:
            raise RuntimeError("Duplicate attachment")
        with self._operation("reset", requires_reset=False):
            self._state = self._observe()
            return self._state

    def close(self):
        try:
            super().close()
        finally:
            self.resources.close()
