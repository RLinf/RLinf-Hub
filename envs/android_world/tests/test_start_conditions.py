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

"""Exercise cold-clone setup without a device."""

import datetime
from types import SimpleNamespace

import pytest
from android_world.env import device_constants
from android_world.utils import datetime_utils
from android_world_adapter import start_conditions as conditions
from android_world_adapter.observations import read_events
from android_world_adapter.trajectory import sample_trajectory

from tests.test_admission import session
from tests.test_start_evidence import _reference

TARGET = device_constants.DT + datetime.timedelta(hours=5)
EPOCH = int(TARGET.timestamp())
SIGNAL = "    mSignalStrength=SignalStrength:{mLte=CellSignalStrengthLte: level=0,mWcdma=CellSignalStrengthWcdma: ss=-55 level=4,primary=CellSignalStrengthWcdma}"
NOTE = "0|org.example|24|tag|10101"


def reading(*, delta=0, level=4, notes=()):
    signal = SIGNAL.replace("level=4", f"level={level}")
    return "\n".join(
        [
            "0",
            "0",
            "24",
            "UTC",
            signal,
            "notifications",
            *notes,
            str(EPOCH + delta),
            "complete",
        ]
    )


@pytest.mark.parametrize(
    "old,new",
    [
        ("complete", ""),
        ("notifications", "bad"),
        ("primary", "unavailable"),
        ("level=4", "level=5"),
        (SIGNAL, SIGNAL + "\n" + SIGNAL),
        ("notifications", "notifications\nservice unavailable"),
        (str(EPOCH), "unknown"),
    ],
)
def test_unproven_conditions_are_not_quiet(old, new):
    with pytest.raises(ValueError):
        conditions._parse(reading().replace(old, new))


@pytest.fixture
def device(monkeypatch):
    monkeypatch.delenv("ANDROID_WORLD_SYSTEM_NOTIFICATION_ID", raising=False)
    env = SimpleNamespace(controller=object())
    commands = []
    logs = []
    clock = SimpleNamespace(value=0)

    def sleep(s):
        clock.value += s

    monkeypatch.setattr(
        conditions, "time", SimpleNamespace(monotonic=lambda: clock.value, sleep=sleep)
    )

    def run(cmd, **opts):
        assert cmd[:3] == ["adb", "-s", "emulator-5564"]
        assert opts["check"] and opts["timeout"] <= 6
        commands.append(cmd[3:])
        if cmd[3:] == ["emu", "gsm", "signal-profile", "4"]:
            return SimpleNamespace(stdout=dev.reply)
        assert cmd[3:] == ["shell", conditions._READ]
        return SimpleNamespace(stdout=dev.readings.pop(0))

    monkeypatch.setattr(conditions.subprocess, "run", run)

    def set_time(controller, target):
        assert controller is env.controller and target == TARGET
        commands.append("clock")

    monkeypatch.setattr(datetime_utils, "set_datetime", set_time)
    dev = SimpleNamespace(
        env=env,
        task=SimpleNamespace(device_time=TARGET),
        clock=clock,
        logs=logs,
        commands=commands,
        readings=[reading(), reading(delta=1)],
        reply="OK\r\n",
    )
    dev.guard = conditions.StartConditions(
        "adb", 5564, lambda kind, **data: logs.append((kind, data))
    )
    return dev


def test_wait_for_two_clean_reads_and_respect_task_time(device):
    device.readings[:0] = [reading(level=3), reading(), reading(notes=[NOTE])]
    g = device.guard
    g.prepare(device.env, device.task)
    assert device.clock.value == 4
    assert device.logs[2][1]["state"]["notifications"] == 1
    assert NOTE not in str(device.logs)
    assert device.commands.count("clock") == 2
    device.readings = [reading(delta=d) for d in (2, 3, 4, 5)]
    device.clock.value += 2
    start = len(device.commands)
    for phase in ("initialized", "witness", "witness", "request"):
        state = g.verify(phase)
        device.clock.value += 1
        assert state["target_epoch"] == EPOCH and state["notifications"] == 0
    assert all(c[0] == "shell" for c in device.commands[start:])


@pytest.mark.parametrize("sample", [reading(level=3), reading(notes=[NOTE])])
def test_persistent_noise_does_not_pass_or_get_cleared(device, sample):
    device.readings = [sample] * 21
    with pytest.raises(TimeoutError):
        device.guard.prepare(device.env, device.task)
    assert device.clock.value == 20
    assert device.commands.count("clock") == 1
    assert not any(t in conditions._READ for t in ("snooze", "cancel", "disable"))


@pytest.mark.parametrize(
    "change",
    [
        reading(level=3),
        reading(notes=[NOTE]),
        reading(delta=60),
        reading(delta=-1),
        reading(delta=8),
        reading().replace("UTC", "GMT"),
        reading().replace("24\n", "12\n"),
        reading().replace("0\n", "1\n", 1),
        reading().replace("0\n24", "1\n24"),
    ],
)
def test_drift_after_setup_is_not_repaired(device, change):
    device.guard.prepare(device.env, device.task)
    device.readings = [reading(), change]
    device.guard.verify("initialized")
    with pytest.raises(ValueError):
        device.guard.verify("witness")
    assert device.commands.count("clock") == 2


def test_pinned_system_notice_must_be_the_only_notice_throughout_reset(
    device, monkeypatch
):
    notice = "-1|android|55|null|1000"
    monkeypatch.setenv("ANDROID_WORLD_SYSTEM_NOTIFICATION_ID", "55")
    guard = conditions.StartConditions("adb", 5564, lambda *a, **kw: None)
    device.readings = [
        reading(),
        reading(notes=(notice, NOTE)),
        reading(notes=(notice,)),
        reading(notes=(notice,)),
        reading(notes=(notice,)),
        reading(notes=("-1|android|56|null|1000",)),
    ]
    guard.prepare(device.env, device.task)
    assert device.clock.value == 3
    assert guard.verify("initialized")["system_notification_id"] == "55"
    with pytest.raises(ValueError, match="changed"):
        guard.verify("request")


def test_stuck_clock_is_quarantined(device):
    device.guard.prepare(device.env, device.task)
    device.readings = [reading(), reading()]
    device.guard.verify("initialized")
    device.clock.value += 4
    with pytest.raises(ValueError, match="drifted"):
        device.guard.verify("request")


def test_console_failure_aborts_before_writing_clock(device):
    device.reply = "KO"
    with pytest.raises(RuntimeError, match="signal"):
        device.guard.prepare(device.env, device.task)
    assert len(device.commands) == 1


@pytest.mark.parametrize("change", ["clock", "fingerprint"])
def test_late_drift_blocks_a_pixel_identical_request_and_keeps_evidence(
    tmp_path, change
):
    reference = _reference(tmp_path / "ref")
    path = tmp_path / "later"
    s = session(path)

    def drift():
        raise ValueError("Changed after fingerprint")

    if change == "clock":
        s.verify_start = drift
    else:
        from android_world_adapter.admission import digest

        def changed_fixture(_):
            data = b'{"fixture":"wifi","seed":10}'
            (path / "initial.json").write_bytes(data)
            return digest(data)

        s.fingerprint = changed_fixture
    result = sample_trajectory(
        s,
        lambda *_: pytest.fail("unexpected inference"),
        max_steps=2,
        expected_start=reference,
    )
    assert result.status == "initialization_error"
    assert result.reward is None and not result.trainable
    ev = read_events(path)
    assert [e["matched"] for e in ev if e["event"] == "start_comparison"] == [True]
    assert not any(e["event"] in ("request", "dispatch") for e in ev)
    assert ev[-1]["label"] == "inconsistent_start"


def test_cleanup_failure_cancels_start_retry(tmp_path):
    reference = _reference(tmp_path / "ref")
    s = session(tmp_path / "later")
    s.env.target = "other network"
    close = s.video.close

    def fail_flush():
        close()
        raise OSError("encoder flush failed")

    s.video.close = fail_flush
    result = sample_trajectory(
        s,
        lambda *_: pytest.fail("unexpected inference"),
        max_steps=2,
        expected_start=reference,
    )
    assert result.status == "cleanup_error"
    assert result.environment_fault is None and result.reward is None
