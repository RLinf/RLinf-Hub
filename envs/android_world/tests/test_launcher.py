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

import os
import socket
import subprocess
import sys
import time
from subprocess import TimeoutExpired
from unittest.mock import Mock

import pytest
from android_world_adapter import launcher


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.setattr(launcher.shutil, "which", lambda name: name)
    run = Mock(return_value=Mock(returncode=0, stdout="1\n"))
    spawn = Mock()
    spawn.return_value.poll.return_value = None
    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(launcher.subprocess, "Popen", spawn)
    return run, spawn


def start(avd=None):
    return launcher.emulator(avd=avd, console_port=5556, grpc_port=8556, timeout=10)


def test_attach_only(tools):
    run, spawn = tools
    with start() as adb:
        assert adb == "adb"
    assert run.call_args.args[0][1:3] == ["-s", "emulator-5556"]
    spawn.assert_not_called()


def test_launch_and_cleanup_on_setup_failure(tools):
    _, spawn = tools
    with pytest.raises(RuntimeError, match="setup failed"), start("Pixel"):
        raise RuntimeError("setup failed")
    assert spawn.call_args.args[0][1:7] == [
        "-avd",
        "Pixel",
        "-port",
        "5556",
        "-grpc",
        "8556",
    ]
    spawn.return_value.terminate.assert_called_once()
    spawn.return_value.wait.assert_called_once()


def test_software_mode_requires_a_dedicated_avd(tools):
    with (
        pytest.raises(ValueError, match="--software requires --avd"),
        launcher.emulator(
            avd=None, console_port=5556, grpc_port=8556, timeout=10, software=True
        ),
    ):
        pytest.fail("Software mode must not attach to a shared emulator")


def test_software_mode_selects_cpu_and_software_rendering(tools):
    _, spawn = tools
    with launcher.emulator(
        avd="Pixel", console_port=5556, grpc_port=8556, timeout=10, software=True
    ):
        command = spawn.call_args.args[0]
        assert command[command.index("-accel") + 1] == "off"
        assert command[command.index("-gpu") + 1] == "swiftshader"
        assert "-no-boot-anim" in command


def test_boot_timeout_reaps_process(tools, monkeypatch):
    run, spawn = tools
    run.side_effect = TimeoutExpired("adb", 5)
    monkeypatch.setattr(launcher.time, "monotonic", Mock(side_effect=[0, 0, 10, 10]))
    spawn.return_value.wait.side_effect = [TimeoutExpired("emulator", 10), 0]
    with pytest.raises(TimeoutError, match="ADB timed out"), start("Pixel"):
        pytest.fail("Boot did not complete")
    spawn.return_value.kill.assert_called_once()


def test_port_in_use_never_starts_or_connects(tools):
    run, spawn = tools
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        with (
            pytest.raises(RuntimeError, match=str(port)),
            launcher.emulator(
                avd="Pixel", console_port=5556, grpc_port=port, timeout=10
            ),
        ):
            pytest.fail("Port occupied")
    run.assert_not_called()
    spawn.assert_not_called()


def test_real_child_reaped_after_failed_boot(monkeypatch):
    # Use a real OS process instead of the SDK emulator, without touching a device.
    with subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(20)"]
    ) as child:
        try:
            monkeypatch.setattr(launcher, "_tool", lambda name, directory: name)
            monkeypatch.setattr(subprocess, "Popen", lambda *args: child)
            monkeypatch.setattr(
                subprocess, "run", Mock(side_effect=OSError("ADB failed"))
            )
            with pytest.raises(OSError, match="ADB failed"), start("Pixel"):
                pytest.fail("Unexpected boot")
            assert child.returncode is not None
        finally:
            if child.poll() is None:
                child.kill()


@pytest.mark.skipif(
    os.getenv("ANDROID_WORLD_DEVICE_TEST") != "1", reason="needs a dedicated emulator"
)
def test_device_replay():
    """Operate Android Settings and verify native scores on a real AVD."""
    from android_world import registry
    from android_world.env import env_launcher, json_action
    from android_world_adapter import AndroidWorldSession

    tasks = registry.TaskRegistry()
    task_type = tasks.get_registry(tasks.ANDROID_WORLD_FAMILY)["SystemWifiTurnOn"]
    with launcher.emulator(
        avd=os.getenv("ANDROID_WORLD_AVD") or None,
        console_port=5554,
        grpc_port=8554,
        timeout=1800 if os.getenv("ANDROID_WORLD_AVD") else 180,
        software=os.getenv("ANDROID_WORLD_SOFTWARE") == "1",
    ) as adb:
        env = env_launcher.load_and_setup_env(adb_path=adb)
        task = task_type(task_type.generate_random_params())
        with AndroidWorldSession(env, task) as session:
            initial = session.reset()
            wait = session.step(json_action.JSONAction(action_type="wait"))
            assert wait.observation is initial
            assert session.evaluate() == 0.0

            state = session.step(
                json_action.JSONAction(action_type="open_app", app_name="settings")
            ).next_observation
            for targets in (
                ("Network & internet",),
                ("Internet",),
                ("Use Wi-Fi", "Wi-Fi"),
            ):
                # Slow emulators may still return the previous screen or an empty tree.
                deadline = time.monotonic() + 120
                while True:
                    labels = [
                        (element.text or "").replace("\u2011", "-")
                        for element in state.ui_elements
                    ]
                    target = next((text for text in targets if text in labels), None)
                    if target is not None:
                        break
                    if time.monotonic() >= deadline:
                        pytest.fail(
                            f"Timed out waiting for {targets}; last labels: {labels}"
                        )
                    state = session.step(
                        json_action.JSONAction(action_type="wait")
                    ).next_observation
                transition = session.step(
                    json_action.JSONAction(
                        action_type="click", index=labels.index(target)
                    )
                )
                assert transition.action_error is None
                assert transition.observation is state
                state = transition.next_observation

            session.step(json_action.JSONAction(action_type="wait"))
            assert session.evaluate() == 1.0

    # A fresh public-CLI episode must reset Wi-Fi and score zero.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "android_world_adapter",
            "--boot-timeout",
            "180",
            "SystemWifiTurnOn",
            '{"action_type":"wait"}',
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    assert "wait (" in result.stdout
    assert "score 0.0" in result.stdout
