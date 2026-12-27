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
import time
from contextlib import ExitStack
from pathlib import Path

from android_world.task_evals.single.clock import ClockTimerEntry
from android_world.task_evals.single.contacts import ContactsNewContactDraft

from .admission import WAIT_EFFECT, export_group
from .cold_start import ColdVideoSession
from .device_evidence import launch_activity, reset_witness, visible_effect
from .grading import Finding
from .groups import GroupResult, TrainingBudget, sample_group
from .phone_tasks import WifiAndApp, _wifi_enabled, inventory_digest, verify_wifi_app
from .sampling import InferenceBackend
from .trajectory import JsonActionCodec, ObservationPolicy, TrajectoryResult
from .video import Selection


def _witness(s):
    record = reset_witness(s)
    if isinstance(s.task, WifiAndApp):
        fixture, enabled = s.task._fixture(s.env)
        if enabled is not False or fixture != (
            s.task.packages,
            s.task.disabled,
            s.task.available,
        ):
            raise ValueError("Unexpected fixture state")
        record.update(
            available=s.task.available,
            enabled=False,
            inventory_sha256=inventory_digest(fixture[0], fixture[1]),
        )
    return record


def _probe(s, action, before, after):
    if action.type == "wait":
        return WAIT_EFFECT
    service = _wifi_enabled if isinstance(s.task, WifiAndApp) else None
    return visible_effect(s, action, before, after, read_checked=service)


def _experimental_probe(s, action, before, after):
    from .interaction import EXTRA, confirm_input, observe

    if action.type in EXTRA or action.type in ("click", "long_press"):
        effect = observe(action, before, after)
        if effect is not None:
            if action.type in ("input_text", "click") and not confirm_input(s, after):
                return None
            # Even a standard tap can rely on a diagnostic-only focus/selection probe.
            s.exclusions.add("experimental_actions")
            return effect
        if action.type in EXTRA:
            return None
    return _probe(s, action, before, after)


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


def _write_ledger(folder: Path, **ledger) -> None:
    with (folder / "experiment.json").open("x", encoding="utf-8") as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)


def _entry(i: int, ep: TrajectoryResult, retry: bool = False) -> dict:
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
        "regional_rejection": ep.regional_rejection,
    }


def _stats(episodes) -> dict:
    attempts = list(episodes)
    rewards = [ep.reward for ep in attempts if ep.reward is not None]
    eligible = [ep.reward for ep in attempts if ep.trainable]
    return {
        "attempts": len(attempts),
        "scored": len(rewards),
        "negative": rewards.count(0),
        "eligible_negative": eligible.count(0),
        "eligible": len(eligible),
        "unscored": len(attempts) - len(rewards),
    }


def collection_codec(
    *, experimental_actions: bool, structured_editor: bool
) -> JsonActionCodec:
    """Share the explicit model observation contract with custom rollout drivers."""
    return JsonActionCodec(
        normalized=True,
        verified_only=True,
        touch_hints=True,
        experimental_actions=experimental_actions,
        structured_editor=structured_editor,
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
    restore_budget_s: int = 0,
    post_search_timeout: float | None = None,
    retry_environment: bool = False,
    experimental_actions: bool = False,
    structured_editor: bool = False,
    budget: TrainingBudget | None = None,
) -> GroupResult:
    """Run one fixed group on disposable clones of an offline source AVD.

    Supply a trusted schema-capable backend and a fresh private output path.
    Snapshot branches reuse leased ports serially. Cold starts advance by two.
    retry_environment allows one fresh episode per proven environment fault. The caller
    owns export and must check GroupResult.trainable. In experiment mode,
    attempt every registered position and retain a ledger of all outcomes.
    A regional recheck can continue an experiment but excludes it from training.
    Reserve restore_budget_s seconds for reaching the first snapshot request.
    post_search_timeout extends only the search for a stable post-action frame.
    Actual experimental actions and selected editor views exclude the episode.
    Training batches stop a group once a final slot is ineligible.
    """
    if type(experiment) is not bool or type(regional_recheck) is not bool:
        raise ValueError("Expected boolean experiment and recheck flags")
    if type(experimental_actions) is not bool or (
        experimental_actions and not experiment
    ):
        raise ValueError("Experimental actions require experiment mode")
    if type(structured_editor) is not bool or (
        structured_editor and not experimental_actions
    ):
        raise ValueError("Structured editor requires experimental actions")
    if regional_recheck and not experiment:
        raise ValueError("Regional rechecks require experiment mode")
    if type(snapshot) is not bool or type(retry_environment) is not bool:
        raise ValueError("Expected boolean snapshot and retry flags")
    if type(restore_budget_s) is not int or not 0 <= restore_budget_s < 60:
        raise ValueError("Expected a restore budget of 0 to 59 whole seconds")
    if restore_budget_s and not snapshot:
        raise ValueError("A restore budget requires snapshots")
    if type(size) is not int or size < 2:
        raise ValueError("Comparisons require at least two episodes")
    if budget is not None and (experiment or name in ("timer", "draft")):
        raise ValueError("Training requires a verified task outside experiment mode")
    selection = Selection(post_search_timeout=post_search_timeout)
    task_factory, apps, scenario = _fixture(name)
    folder.mkdir(parents=True, exist_ok=False)
    probe = _experimental_probe if experimental_actions else _probe
    policy = ObservationPolicy(effect=probe, max_replans=0)
    indices = iter(range(1, size + 1))
    options = {
        "source": source,
        "task_factory": task_factory,
        "seed": seed,
        "probe": _witness,
    }
    plan = {
        "requested": size,
        "snapshot": snapshot,
        "retry_environment": retry_environment,
    }
    if experimental_actions:
        plan["experimental_actions"] = True
    if structured_editor:
        plan["structured_editor"] = True
    if post_search_timeout is not None:
        plan["post_search_timeout"] = post_search_timeout
    with ExitStack() as storage:
        if snapshot:
            from .snapshot import Branch, InsufficientStartTime, Snapshot

            plan["restore_budget_s"] = restore_budget_s

            def build_parent(directory):
                home = storage.enter_context(
                    tempfile.TemporaryDirectory(prefix="aw-parent-")
                )
                return Snapshot(
                    Path(home),
                    folder / directory,
                    policy,
                    console_port=console_port,
                    grpc_port=grpc_port,
                    restore_budget_s=restore_budget_s,
                    **options,
                )

            try:
                try:
                    parent = build_parent("parent")
                except InsufficientStartTime as exc:
                    if getattr(exc, "__notes__", None):
                        raise  # Cleanup failed.
                    storage.close()
                    plan["parent_retry"] = str(exc)
                    parent = build_parent("parent-retry")
            except Exception as exc:
                # No candidate was sampled. Keep this group in the denominator.
                cause = exc.__cause__ or exc
                _write_ledger(
                    folder,
                    **plan,
                    group_status="parent_error",
                    trainable=False,
                    detail=f"{type(cause).__name__}: {cause}",
                    slots=[],
                    replaced=[],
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
            if post_search_timeout is not None:
                session.selection = selection
            return session

        group = sample_group(
            make,
            backend,
            group_size=size,
            continue_after_failure=experiment or (snapshot and budget is None),
            budget=budget,
            replacement=make if retry_environment else None,
            max_steps=12,
            codec=collection_codec(
                experimental_actions=experimental_actions,
                structured_editor=structured_editor,
            ),
            constrained=True,
            policy=policy,
            allowed_apps=apps,
            scenario=scenario,
            verify=_verify,
        )
    if experiment or snapshot or retry_environment or budget is not None:
        originals = dict(group.replaced)

        episodes = group.episodes
        first = (originals.get(i, ep) for i, ep in enumerate(episodes, 1))
        _write_ledger(
            folder,
            **plan,
            selection={
                "first": _stats(first),
                "replacement": _stats(episodes[i - 1] for i in originals),
                "final": _stats(episodes),
            },
            regional_recheck=regional_recheck,
            group_status=group.status,
            exclusions=group.exclusions,
            trainable=group.trainable,
            replaced=[_entry(i, ep) for i, ep in group.replaced],
            slots=[_entry(i, ep, i in originals) for i, ep in enumerate(episodes, 1)],
        )
    return group


def collect_training_batch(
    name: str,
    backend: InferenceBackend,
    *,
    source: Path,
    folder: Path,
    console_port: int,
    grpc_port: int,
    size: int,
    episode_budget: int,
    seed: int = 9127,
    restore_budget_s: int = 0,
    post_search_timeout: float | None = None,
    retry_environment: bool = False,
) -> list[Path]:
    """Export intact snapshot groups under a fixed attempt cap, including retries.

    Each group starts from a fresh parent. Never transfer episodes or select
    replacements by reward. A parent or export failure propagates to the caller.
    """
    if (
        type(size) is not int
        or size < 2
        or type(episode_budget) is not int
        or episode_budget < size
    ):
        raise ValueError("Budget must cover at least one full group of two or more")
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    budget = TrainingBudget(episode_budget)
    started = time.monotonic()
    exports = []
    groups = []
    while budget.remaining >= size:
        directory = folder / f"{len(groups) + 1:04d}"
        group = collect_group(
            name,
            backend,
            source=source,
            folder=directory,
            console_port=console_port,
            grpc_port=grpc_port,
            size=size,
            seed=seed,
            snapshot=True,
            restore_budget_s=restore_budget_s,
            post_search_timeout=post_search_timeout,
            retry_environment=retry_environment,
            budget=budget,
        )
        groups.append(
            {
                "directory": directory.name,
                "attempts": len(group.episodes) + len(group.replaced),
                "exclusions": group.exclusions,
            }
        )
        if group.trainable:
            path = directory / "group.json"
            export_group(group, path)
            exports.append(path)
        elif {
            "cleanup_error",
            "duplicate_response_error",
            "missing_or_invalid_generation",
            "policy_changed",
        }.intersection(group.exclusions):
            break
        del group
    with (folder / "batch.json").open("x", encoding="utf-8") as f:
        json.dump(
            {
                "task": name,
                "seed": seed,
                "size": size,
                "episode_budget": episode_budget,
                "remaining": budget.remaining,
                "elapsed_s": time.monotonic() - started,
                "groups": groups,
                "exports": [str(p.relative_to(folder)) for p in exports],
                "exported_episodes": len(exports) * size,
            },
            f,
            indent=2,
        )
    return exports
