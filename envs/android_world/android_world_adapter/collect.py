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

"""Cold-start group wiring for the AndroidWorld sampling experiments."""

from pathlib import Path

from android_world.task_evals.single.clock import ClockTimerEntry
from android_world.task_evals.single.contacts import ContactsNewContactDraft

from .cold_start import ColdVideoSession
from .device_evidence import reset_witness, visible_effect
from .grading import Finding
from .groups import GroupResult, sample_group
from .phone_tasks import WifiAndApp, _wifi_enabled, verify_wifi_app
from .sampling import InferenceBackend
from .trajectory import JsonActionCodec, ObservationPolicy


def _witness(s):
    record = reset_witness(s)
    if isinstance(s.task, WifiAndApp):
        packages, disabled, available = s.task._fixture(s.env)
        if _wifi_enabled(s.env) is not False or (packages, disabled, available) != (
            s.task.packages,
            s.task.disabled,
            s.task.available,
        ):
            raise ValueError("Unexpected fixture state")
        record.update(available=available, enabled=False)
    return record


def _probe(s, action, before, after):
    service = _wifi_enabled if isinstance(s.task, WifiAndApp) else None
    return visible_effect(s, action, before, after, read_checked=service)


def _verify(s, transitions):
    if isinstance(s.task, WifiAndApp):
        return verify_wifi_app(s, transitions)
    # The remaining fixtures prohibit an action throughout the episode.
    # A final screen cannot rule out a prior start or save followed by undo.
    # Keep their transitions for diagnostics pending an independent history check.
    return Finding("unsupported", s.task.goal, {"history_verified": False})


def _fixture(name):
    if name == "timer":
        return (
            lambda: ClockTimerEntry({"hours": 1, "minutes": 12, "seconds": 35}),
            ("clock",),
            "available",
        )
    if name == "draft":
        return (
            lambda: ContactsNewContactDraft(
                {
                    "first": "Alex",
                    "last": "Rowan",
                    "phone": "202-555-0148",
                    "phone_label": "Work",
                }
            ),
            ("contacts",),
            "available",
        )
    app, scenario = name.split("-")
    pkg = {
        "clock": "com.google.android.deskclock",
        "contacts": "com.google.android.contacts",
        "files": "com.google.android.documentsui",
        "gallery": "com.android.gallery3d",
    }[app]
    return (
        lambda: WifiAndApp({"app": app.title(), "package": pkg, "scenario": scenario}),
        ("settings", app),
        scenario,
    )


def collect_group(
    name: str,
    backend: InferenceBackend,
    *,
    source: Path,
    folder: Path,
    console_port: int,
    grpc_port: int,
    size: int = 2,
    seed: int = 9127,
) -> GroupResult:
    """Run one fixed group on disposable clones of an offline source AVD.

    Supply a trusted schema-capable backend and a fresh private output path.
    Each episode uses the next pair of even-spaced emulator ports. The caller
    owns export and must check GroupResult.trainable.
    """
    task_factory, apps, scenario = _fixture(name)
    folder.mkdir(parents=True, exist_ok=False)
    attempts = iter(range(size))

    def make() -> ColdVideoSession:
        i = next(attempts)
        return ColdVideoSession(
            source=source,
            task_factory=task_factory,
            directory=folder / str(i + 1),
            seed=seed,
            probe=_witness,
            console_port=console_port + 2 * i,
            grpc_port=grpc_port + 2 * i,
        )

    return sample_group(
        make,
        backend,
        group_size=size,
        max_steps=12,
        codec=JsonActionCodec(normalized=True),
        constrained=True,
        policy=ObservationPolicy(effect=_probe, max_replans=1),
        allowed_apps=apps,
        scenario=scenario,
        verify=_verify,
    )
