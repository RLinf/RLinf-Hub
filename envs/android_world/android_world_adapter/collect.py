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

"""Cold-start and snapshot group wiring for the AndroidWorld sampling experiments."""

import json
import tempfile
from contextlib import ExitStack
from pathlib import Path

from android_world.task_evals.single.clock import ClockTimerEntry
from android_world.task_evals.single.contacts import ContactsNewContactDraft

from .admission import WAIT_EFFECT
from .cold_start import ColdVideoSession
from .device_evidence import launch_activity, reset_witness, visible_effect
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
    if action.type == "wait":
        return WAIT_EFFECT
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
        # Keep the same actions across scenarios without offering an alias
        # that this AndroidWorld installation cannot launch explicitly.
        ("settings", app) if launch_activity(app, pkg) else ("settings",),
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
    experiment: bool = False,
    regional_recheck: bool = False,
    snapshot: bool = False,
    retry_environment: bool = False,
) -> GroupResult:
    """Run one fixed group on disposable clones of an offline source AVD.

    Supply a trusted schema-capable backend and a fresh private output path.
    Snapshot branches reuse leased ports serially. Cold starts advance by two.
    retry_environment allows one fresh episode per proven environment fault. The caller
    owns export and must check GroupResult.trainable. In experiment mode,
    attempt every registered position and retain a ledger of all outcomes.
    A regional recheck can continue an experiment but excludes it from training.
    """
    if type(experiment) is not bool or type(regional_recheck) is not bool:
        raise ValueError("Expected boolean experiment and recheck flags")
    if regional_recheck and not experiment:
        raise ValueError("Regional rechecks require experiment mode")
    if type(snapshot) is not bool or type(retry_environment) is not bool:
        raise ValueError("Expected boolean snapshot and retry flags")
    if type(size) is not int or size < 2:
        raise ValueError("Comparisons require at least two episodes")
    task_factory, apps, scenario = _fixture(name)
    folder.mkdir(parents=True, exist_ok=False)
    policy = ObservationPolicy(effect=_probe, max_replans=0)
    indices = iter(range(1, size + 1))
    options = {
        "source": source,
        "task_factory": task_factory,
        "seed": seed,
        "probe": _witness,
    }
    with ExitStack() as stack:
        if snapshot:
            from .snapshot import Branch, Snapshot

            home = Path(
                stack.enter_context(tempfile.TemporaryDirectory(prefix="aw-parent-"))
            )
            try:
                parent = Snapshot(
                    home,
                    folder / "parent",
                    policy,
                    console_port=console_port,
                    grpc_port=grpc_port,
                    **options,
                )
            except Exception as exc:
                # No candidate was sampled. Keep this group in the denominator.
                with (folder / "experiment.json").open("x", encoding="utf-8") as f:
                    json.dump(
                        {
                            "requested": size,
                            "snapshot": True,
                            "retry_environment": retry_environment,
                            "group_status": "parent_error",
                            "trainable": False,
                            "detail": f"{type(exc).__name__}: {exc}",
                            "slots": [],
                            "replaced": [],
                        },
                        f,
                        indent=2,
                    )
                raise

        def make(position=None):
            retry = position is not None
            if not retry:
                position = next(indices)
            directory = folder / (f"{position}-retry" if retry else str(position))
            if snapshot:
                session = Branch(parent, directory)
            else:
                offset = 2 * (position - 1)
                session = ColdVideoSession(
                    directory=directory,
                    console_port=console_port + offset,
                    grpc_port=grpc_port + offset,
                    **options,
                )
            session.experimental_recheck = regional_recheck
            return session

        group = sample_group(
            make,
            backend,
            group_size=size,
            continue_after_failure=experiment or snapshot,
            replacement=make if retry_environment else None,
            max_steps=12,
            codec=JsonActionCodec(normalized=True, verified_only=True),
            constrained=True,
            policy=policy,
            allowed_apps=apps,
            scenario=scenario,
            verify=_verify,
        )
    if experiment or snapshot or retry_environment:
        originals = dict(group.replaced)

        def entry(i, ep, retry=False):
            return {
                "position": i,
                "directory": f"{i}-retry" if retry else str(i),
                "status": ep.status,
                "label": ep.label,
                "reward": ep.reward,
                "detail": ep.detail,
                "exclusions": ep.exclusions,
                "eligible": ep.trainable,
                "replies": sum(step.output is not None for step in ep.steps),
                "environment_fault": ep.environment_fault,
            }

        def stats(episodes):
            episodes = list(episodes)
            return {
                "attempts": len(episodes),
                "scored": sum(ep.reward is not None for ep in episodes),
                "negative": sum(ep.reward == 0 for ep in episodes),
                "eligible_negative": sum(
                    ep.reward == 0 and ep.trainable for ep in episodes
                ),
                "eligible": sum(ep.trainable for ep in episodes),
                "unscored": sum(ep.reward is None for ep in episodes),
            }

        ledger = {
            "selection": {
                "first": stats(
                    originals.get(i, ep) for i, ep in enumerate(group.episodes, 1)
                ),
                "replacement": stats(group.episodes[i - 1] for i in originals),
                "final": stats(group.episodes),
            },
            "requested": size,
            "snapshot": snapshot,
            "retry_environment": retry_environment,
            "regional_recheck": regional_recheck,
            "group_status": group.status,
            "exclusions": group.exclusions,
            "trainable": group.trainable,
            "replaced": [entry(i, ep) for i, ep in group.replaced],
            "slots": [
                entry(i, ep, i in originals) for i, ep in enumerate(group.episodes, 1)
            ],
        }
        with (folder / "experiment.json").open("x", encoding="utf-8") as f:
            json.dump(ledger, f, ensure_ascii=False, indent=2)
    return group
