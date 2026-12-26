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

"""Fail-closed training admission for recorded, independently verified rollouts."""

import hashlib
import json
import os
from bisect import bisect_right
from dataclasses import asdict, dataclass
from functools import cache, partial
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

from .grading import Finding, grade
from .observations import Evidence, indexed, read_events, read_forest, recording_covers


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return json.dumps(
        data, sort_keys=True, allow_nan=False, ensure_ascii=False
    ).encode()


def input_record(png, prompt, history):
    return {
        "image": digest(png),
        "prompt": digest(prompt.encode()),
        "history": [(digest(frame), action.as_dict()) for frame, action in history],
    }


@dataclass(frozen=True)
class Effect:
    """A trusted read-only probe must supply a stable, comparable state witness."""

    verdict: str
    evidence: str

    def __post_init__(self):
        if (
            self.verdict not in ("changed", "no_effect")
            or not isinstance(self.evidence, str)
            or not self.evidence.strip()
        ):
            raise ValueError("Invalid effect evidence")


WAIT_EFFECT = Effect("no_effect", "read_only_wait")


@dataclass(frozen=True)
class GroupSlot:
    """Assigned before inference. A retry names its excluded predecessor."""

    group_id: str
    size: int
    position: int
    replaces: str | None = None
    fault: str | None = None


@dataclass(frozen=True)
class Admission:
    directory: Path
    checksum: str
    cohort: str
    episode_id: str
    reasons: tuple[str, ...]
    slot: GroupSlot | None = None


def _tokens(ids):
    return (
        isinstance(ids, list)
        and bool(ids)
        and all(type(t) is int and t >= 0 for t in ids)
    )


def protocol(trace, request_id, text, inputs):
    """Only the generating worker can attest to tokenization and behavior probabilities."""
    fields = ("policy", "tokenizer", "template", "processor", "decoding")
    if (
        not isinstance(trace, dict)
        or not request_id
        or trace.get("request_id") != request_id
        or trace.get("input_sha256") != digest(encode(inputs))
        or trace.get("text_sha256") != digest(text.encode())
        or not all(isinstance(trace.get(k), str) and trace[k].strip() for k in fields)
        or type(trace.get("seed")) is not int
        or trace["seed"] < 0
        or not _tokens(trace.get("input_ids"))
        or not _tokens(trace.get("output_ids"))
    ):
        return None
    # Only SGLang rewrites the processor's image placeholders into padding IDs.
    decoding = trace["decoding"].lstrip()
    try:
        engine = (
            json.loads(decoding).get("engine", "") if decoding.startswith("{") else ""
        )
    except ValueError:
        return None
    if not isinstance(engine, str):
        return None
    if "processor_ids" in trace or engine.startswith(("transformers-", "sglang-")):
        prefix, ids = trace.get("processor_ids"), trace["input_ids"]
        if (
            not _tokens(prefix)
            or len(prefix) != len(ids)
            or (not engine.startswith("sglang-") and prefix != ids)
        ):
            return None
    n = len(trace["output_ids"])
    mask, probs = trace.get("loss_mask"), trace.get("logprobs")
    if not all(isinstance(a, list) and len(a) == n for a in (mask, probs)):
        return None
    if not any(mask) or not all(type(x) is int and x in (0, 1) for x in mask):
        return None
    if not all(type(x) in (int, float) and -1e308 <= x <= 0 for x in probs):
        return None
    return {k: trace[k] for k in fields}


def claim(path, record):
    """Persist the intent before calling the device. Never reuse a pending ID."""
    with path.open("xb") as f:
        f.write(encode(record))
        f.flush()
        os.fsync(f.fileno())
    if os.name == "nt":
        # Windows does not expose directory fsync through os.open.
        return
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def artifact_digests(root):
    """The manifest covers every file in the episode directory except itself."""
    return {
        p.name: file_digest(p)
        for p in root.iterdir()
        if p.is_file() and p.name != "episode.json"
    }


class _EpisodeChecks:
    """Each seal or independent replay gets a fresh, bounded set of checks."""

    def __init__(self, root, records, evidence: Evidence, files, changes=()):
        self.root, self.records, self.files = root, records, files
        self.evidence = evidence
        self.changes = list(changes)
        self.captures_match = cache(partial(evidence.captures_match, files))

        # Valid only for these records. Answer-only turns cannot attest a dispatch.
        @cache
        def sequence(index, answer):
            return check_sequence(
                evidence, records[index], index, files, root, experimental_answer=answer
            )

        self.sequence = sequence

    def recording_matches(self, video, editor):
        self.source_windows = tuple(video.source_windows())
        lossless = (
            getattr(video, "lossless", False) or "screen.rgb.sha256" in self.files
        )
        valid = recording_covers(
            self.root / "screen.mp4",
            self.evidence.by_kind["selected"],
            self.records,
            lossless,
            editor=editor,
            changes=self.changes,
            probes=(
                (self.evidence.trees[e["tree"]]["video_pts"], e["image"])
                for e in self.evidence.by_kind["regional_read"]
                if e["image"] in self.files
            ),
        )
        self.changes.sort()
        return valid

    def unchanged(self, start, stop):
        """A gap or a late change can overlap even if both endpoints match."""
        return (
            start <= stop
            and bisect_right(self.changes, start) == bisect_right(self.changes, stop)
            and not any(
                received > start and earliest <= stop
                for earliest, received in self.source_windows
            )
        )

    def complete_log(self, events, session, steps):
        """Check the extent of the log once. Each turn binds the contents and order."""
        kinds = self.evidence.by_kind
        sent = [r for r in self.records if "action_id" in r]
        ids = {r["action_id"] for r in sent}
        return (
            len(kinds["record_start"]) == len(kinds["record_end"]) == 1
            and len(kinds["request"]) == len(kinds["reply"]) == len(self.records)
            and len(kinds["validated"]) == steps
            and len(kinds["dispatch"]) == len(kinds["receipt"]) == len(sent)
            and len(kinds["adb"]) == sum(len(r["calls"]) for r in sent)
            and not kinds["quarantined"]
            and events[0]["event"] == "record_start"
            and [e["event"] for e in events[-2:]] == ["evaluation", "record_end"]
            and all(0 <= a["t"] <= b["t"] for a, b in pairwise(events))
            and all(e.get("episode_id") == session.episode_id for e in events)
            and (
                session.recovered
                or not (kinds["recovered"] or kinds["regional_recheck"])
            )
            and (
                not hasattr(session, "event_hash")
                or self.files.get("events.jsonl") == session.event_hash.hexdigest()
            )
            and set(self.evidence.actions) == ids
            and {name for name in self.files if name.endswith(".sending")}
            == {f"{key}.sending" for key in ids}
        )


def _same_post(record, files):
    post = record.get("post")
    return not post or files[post["first_image"]] == files[post["image"]]


def _wire_command(render):
    """Rebuild the wire command in memory without an emulator or ADB connection."""
    from types import SimpleNamespace

    from android_world.env.adb_utils import adb_pb2

    commands = []

    def capture(command):
        commands.append(command)
        return adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.OK)

    render(SimpleNamespace(execute_adb_call=capture))
    if len(commands) != 1:
        return None
    return (
        commands[0].WhichOneof("command"),
        digest(commands[0].SerializeToString(deterministic=True)),
    )


def command_matches(record, render):
    sent = [c for c in record["calls"] if c["actuation"]]
    return len(sent) == 1 and (
        sent[0]["command"],
        sent[0].get("call_sha256"),
    ) == _wire_command(render)


@cache
def _screen_size_query():
    from android_world.env import adb_utils

    return _wire_command(
        partial(
            adb_utils.issue_generic_request, "shell dumpsys input | grep logicalFrame"
        )
    )


def _expected_calls(calls, kind):
    # AsyncAndroidEnv reads logical_screen_size before acting. Attached caches it.
    if calls and not calls[0]["actuation"]:
        if (calls[0]["command"], calls[0].get("call_sha256")) != _screen_size_query():
            return False
        calls = calls[1:]
    return not calls if kind == "wait" else len(calls) == 1 and calls[0]["actuation"]


def _matches_dispatch(record):
    from android_world.env import adb_utils

    from .device_evidence import launch_activity

    action = record["action"]
    kind = action["type"]
    if kind == "wait":
        return not any(c["actuation"] for c in record["calls"])
    if kind == "open_app":
        component = launch_activity(action["app_name"])
        if not component or record.get("component") != component:
            return False
        render = partial(adb_utils.start_activity, component, [], timeout_sec=30)
    elif kind in ("click", "long_press"):
        touch = adb_utils.tap_screen if kind == "click" else adb_utils.long_press
        render = partial(touch, action["x"], action["y"])
    else:
        render = {
            "navigate_home": adb_utils.press_home_button,
            "navigate_back": adb_utils.press_back_button,
        }.get(kind)
    # Other interaction modes are permanently excluded from training.
    return render is None or command_matches(record, render)


def check_evidence(
    events, record, index, files, root=None, *, experimental_answer=False
):
    """Training also requires identical raw RGB post-action reads."""
    return check_sequence(
        events, record, index, files, root, experimental_answer=experimental_answer
    ) and _same_post(record, files)


def check_sequence(
    events, record, index, files, root=None, *, experimental_answer=False
):
    """Bind the decision, dispatch and both reads before comparing images."""
    selected = record["selected"]
    pre = record.get("pre")
    evidence = indexed(events)
    if not evidence.valid or not evidence.confirms(selected, files, root):
        return False
    if (
        not pre
        or pre["image"] not in files
        or pre["tree"] not in evidence.trees
        or not record.get("action")
    ):
        return False
    # The archived input, response and validated action must belong to the
    # same turn. The harness never supplies an alternative action.
    turn = evidence.turns[index]
    if [e["event"] for e in turn] != ["request", "reply", "validated"]:
        return False
    request, reply, validated = turn
    if (
        record["observation_id"] != f"{request['episode_id']}-{index}"
        or record.get("proposed") != record["action"]
        or not selected["verified"] <= request["t"] <= reply["t"]
        or not evidence.captured_between(pre["tree"], reply["t"], validated["t"])
    ):
        return False
    for event, fields in (
        (request, ("observation_id", "inputs", "selected")),
        (reply, ("text", "finish_reason", "request_id", "training_trace")),
        (validated, ("pre", "action")),
    ):
        if any(k not in event or encode(event[k]) != encode(record[k]) for k in fields):
            return False
    kind = record["action"]["type"]
    if experimental_answer or kind in ("completed", "unavailable"):
        return (not experimental_answer or kind == "answer") and not any(
            key in record for key in ("action_id", "calls", "receipt", "post")
        )
    key = record.get("action_id")
    messages = evidence.actions[key]
    kinds = [e["event"] for e in messages]
    if (
        not key
        or key != record["observation_id"]
        or files.get(f"{key}.sending")
        != digest(encode({"action": record["action"], "id": key}))
        or kinds != ["dispatch"] + ["adb"] * len(record["calls"]) + ["receipt"]
        or messages[0]["action"] != record["action"]["type"]
    ):
        return False
    taps = [c for c in record["calls"] if c["command"] == "tap"]
    action = record["action"]
    if not _matches_dispatch(record):
        return False
    if len(taps) != {"click": 1, "double_tap": 2}.get(action["type"], 0) or any(
        (c["x"], c["y"]) != (action["x"], action["y"]) for c in taps
    ):
        return False
    for event, call in zip(messages[1:-1], record["calls"], strict=True):
        if (
            not call.items() <= event.items()
            or not messages[0]["t"]
            <= call["sent"]
            <= call["ack"]
            <= event["t"]
            <= record["receipt"]
        ):
            return False
    post = record.get("post")
    return (
        bool(post)
        and post.get("first_image") == f"{index:02}-first-post.png"
        and post["image"] == f"{index:02}-post.png"
        and post["first_image"] in files
        and post["image"] in files
        and evidence.confirms(post, files, root)
        and messages[-1]["calls"] == len(record["calls"])
        and validated["t"] <= messages[0]["t"] <= record["receipt"] <= messages[-1]["t"]
        and evidence.confirms_effect(
            index, post, record.get("effect"), messages[-1]["t"]
        )
    )


def verify_claims(records, events, root) -> bool:
    """Recompute control ownership from persisted pre-dispatch trees."""
    from .sampling import Action
    from .touch import TOUCH, owner_at, previous_touch

    evidence = indexed(events)
    claims = evidence.by_kind["touch_claim"]
    history = {}
    try:
        for i, rec in enumerate(records):
            if rec.get("action", {}).get("type") not in TOUCH:
                continue
            tree = rec["pre"]["tree"]
            forest = read_forest(root / tree)
            owner = owner_at(forest, Action(**rec["action"]))
            if not owner:
                return False
            event = claims[len(history)]
            (dispatch,) = [
                e
                for e in evidence.actions[rec["action_id"]]
                if e["event"] == "dispatch"
            ]
            (validated,) = [e for e in evidence.turns[i] if e["event"] == "validated"]
            if not (
                event["frame"] == i
                and event.get("prior") == previous_touch(history, owner)
                and event["tree"] == tree
                and validated["pre"] == rec["pre"]
                and encode(validated["action"]) == encode(rec["action"])
                and validated["t"] <= event["t"] <= dispatch["t"]
                and encode(asdict(owner))
                == encode(rec["owner"])
                == encode(event["owner"])
            ):
                return False
            history[i] = owner
        return len(history) == len(claims)
    except (OSError, LookupError, ValueError, TypeError):
        return False


def verify_terminal(events, files, result, *, goal=None, prompts=()) -> bool:
    """Bind the label to both native reads and both independent task checks."""
    evidence = indexed(events)
    kinds, latest = evidence.by_kind, evidence.latest
    if not latest:
        return False
    try:
        a, b = kinds["native_read"]
        first, second = kinds["verifier_read"]
        (summary,) = kinds["evaluation"]
        if result.reward is not None:
            final = kinds["validated"][-1]["action"]["type"]
            termination = (
                final
                if final in ("completed", "unavailable", "answer")
                else "step_limit"
            )
            proof = Finding(result.outcome, first["clause"], first["facts"])
            verdict = grade(
                result.outcome, termination, result.native_score, result.scenario
            )
            if (
                termination != result.termination
                or proof.supported_by(
                    goal if goal is not None else proof.clause, prompts
                )
                != result.outcome
                or any(getattr(result, k) != v for k, v in asdict(verdict).items())
            ):
                return False
        fields = ("label", "outcome", "termination", "report_correct", "reward")
        return (
            latest["t"] <= a["t"] < b["t"] <= first["t"] < second["t"] <= summary["t"]
            and (a["index"], b["index"]) == (first["index"], second["index"]) == (0, 1)
            and a["tree"] != b["tree"]
            and files[a["tree"]] == files[b["tree"]] == files[latest["tree"]]
            and evidence.captured_between(a["tree"], latest["t"], a["t"])
            and evidence.captured_between(b["tree"], a["t"], b["t"])
            and a["score"] == b["score"] == summary["native"] == result.native_score
            and first["outcome"] == second["outcome"] == result.outcome
            and first["facts"] == second["facts"]
            and first["clause"] == second["clause"]
            and all(summary[k] == getattr(result, k) for k in fields)
        )
    except (LookupError, ValueError, TypeError):
        return False


def verify_device_witnesses(record, index, events, root) -> bool:
    """Recompute the claimed transition on both archived post-action trees."""
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from .device_evidence import visual_candidate
    from .sampling import Action

    evidence = indexed(events)

    def state(phase, tree, image="image"):
        with Image.open(root / record[phase][image]) as f:
            pixels = np.asarray(f.convert("RGB"))
        forest = read_forest(root / tree)
        return SimpleNamespace(forest=forest, pixels=pixels)

    try:
        if record["action"]["type"] == "wait":
            # check_evidence verifies both fresh post-receipt observations.
            # The screen may settle on a new window without any device input.
            return record["effect"] == asdict(WAIT_EFFECT) and not any(
                call["actuation"] for call in record["calls"]
            )
        before = state("pre", record["pre"]["tree"])
        for name, image in (("first_tree", "first_image"), ("tree", "image")):
            tree = record["post"][name]
            event = evidence.probe(index, "device_witness", tree)
            probe = evidence.probe(index, "effect_read", tree)
            proof = visual_candidate(
                Action(**record["action"]),
                before,
                state("post", tree, image),
                home=event.get("home"),
            )
            if (
                not proof
                or not evidence.captured_between(tree, record["receipt"], event["t"])
                or not event["t"] <= probe["t"] <= record["post"]["verified"]
                or event["kind_of_change"] != proof[0]
                or probe["evidence"] != event["evidence"]
                or encode(proof) != encode(event["proof"])
                or digest(encode(proof)) != event["evidence"]
                or event["evidence"] != record["effect"]["evidence"]
            ):
                return False
        return True
    except (OSError, LookupError, TypeError, ValueError):
        return False


def _stable_until_handoff(record, checks=None):
    """At export the sealed manifest already binds the full recording and event log."""
    kind = (record.get("action") or {}).get("type")
    if not kind:
        return False
    if kind in ("completed", "unavailable"):
        return True  # The final selection is checked through evaluation.
    start = record["selected"]["pts"]
    if kind == "wait":
        # A change after committing to wait can be the intended effect.
        if checks is None:
            return True
        events = checks.evidence.actions.get(record.get("action_id"))
        return bool(events and checks.unchanged(start, events[0]["t"]))
    first = next((c for c in record.get("calls", ()) if c["actuation"]), None)
    change = first and first.get("last_pixel_change")
    return (
        type(change) in (float, int)
        and 0 <= change <= start <= first["sent"]
        and (checks is None or checks.unchanged(start, first["sent"]))
    )


def _decision_matches(checks, i):
    """Replay the raw JSON response and its actual visual history independently."""
    from PIL import Image

    from .sampling import normalize_action, parse_json

    record = checks.records[i]
    try:
        history = record["inputs"]["history"]
        prior = checks.records[max(0, i - len(history)) : i]
        expected = [(r["inputs"]["image"], r["action"]) for r in prior]
        if encode(history) != encode(expected):
            return False
        action = record["action"]
        raw = parse_json(record["text"])
        if "x" not in action:
            return encode(raw) == encode(action)
        if type(record.get("normalized")) is not bool:
            return False
        with Image.open(checks.root / f"{i:02}.png") as img:
            decoded = normalize_action(
                raw, img.size, normalized=record["normalized"], allowed_apps=()
            )
        return encode(decoded.as_dict()) == encode(action)
    except (OSError, TypeError, ValueError, LookupError):
        return False


def _verify_turn(session, result, checks, i, reasons):
    from .sampling import VERIFIED_ACTIONS

    root, files, records = checks.root, checks.files, checks.records
    record = records[i]
    inputs = record["inputs"]
    if (
        files.get(f"{i:02}.png") != inputs["image"]
        or files.get(f"{i:02}.txt") != inputs["prompt"]
    ):
        reasons.add("input_mismatch")
    if (
        not record.get("action")
        and result.discarded
        and record.get("proposed")
        and "action_id" not in record
    ):
        record["discarded"] = True
        return None
    # The shared sequence and capture checks own missing decisions, trees and effects.
    if (
        record.get("pre")
        and files.get(record["pre"]["image"]) != inputs["image"]
        and not session.recovered
    ):
        reasons.add("pre_dispatch_mismatch")

    kind = (record.get("action") or {}).get("type")
    experimental = "experimental_actions" in session.exclusions
    if not experimental and not result.discarded:
        if kind not in VERIFIED_ACTIONS or not _decision_matches(checks, i):
            reasons.add("unverified_action")
        if "action_id" in record and not _expected_calls(record["calls"], kind):
            reasons.add("unconfirmed_dispatch")
    answer = experimental and kind == "answer"
    if not answer and not _stable_until_handoff(record, checks):
        # Retain a diagnostic score only for an already excluded experiment.
        # The raw training window, recovery exclusion and export check stay strict.
        from .regional import passive_handoff

        if (
            session.recovered
            and "experimental_recheck" in session.exclusions
            and "structured_editor" not in reasons
            and "unmatched_video_pts" not in reasons
            and passive_handoff(checks, i)
        ):
            record["regional_evidence"] = "passive"
        else:
            reasons.add("unverified_display_window")
    if not checks.sequence(i, answer) or not _same_post(record, files):
        reasons.add("incomplete_evidence")
    if i and not result.discarded:
        prior = records[i - 1].get("post", {})
        if (
            prior.get("tree") != record["selected"]["tree"]
            or files.get(prior.get("image")) != inputs["image"]
        ):
            reasons.add("transition_mismatch")
    recipe = protocol(
        record.get("training_trace"), record.get("request_id"), record["text"], inputs
    )
    if recipe is None or record["finish_reason"] != "stop":
        reasons.add("missing_or_invalid_generation")
        recipe = None
    if "action_id" in record:
        if not record.get("receipt") or f"{record['action_id']}.sending" not in files:
            reasons.add("missing_receipt")
        if session.requires_initial_file and not verify_device_witnesses(
            record, i, checks.evidence, root
        ):
            reasons.add("unverified_device_effect")
        if record.get("effect", {}).get("verdict") == "changed":
            sent = [c["sent"] for c in record["calls"] if c["actuation"]]
            if (
                not sent
                or record.get("post", {}).get("pts", -1) <= max(sent)
                or record["post"].get("held")
                or files.get(record["post"].get("image"))
                == files.get(record["pre"]["image"])
            ):
                reasons.add("unverified_visual_change")
    return recipe


def seal_episode(session, result, goal):
    """Called only after encoder flush and successful environment cleanup."""
    root = session.video.directory.resolve()
    reasons = set(session.exclusions)
    if result.status != "scored" or result.reward is None:
        reasons.add("unscored")
    if result.discarded:
        reasons.add("replanned")
    if session.recovered:
        reasons.add("recovered")
    initial = session.initial_fingerprint
    if not isinstance(initial, str) or not initial.strip():
        reasons.add("missing_initial_fingerprint")
    files = artifact_digests(root)
    reset = files.get("initial.json")
    if reset is None:
        reasons.add("missing_initial_file")
    eligibility_only = reasons | {"missing_or_invalid_generation", "policy_changed"}
    records = session.records
    if not records or len(records) != len(result.steps) + len(result.discarded):
        reasons.add("incomplete_history")
    if not all(
        files.get(k) and (root / k).stat().st_size
        for k in ("screen.mp4", "events.jsonl")
    ):
        reasons.add("missing_recording")
    if (reset is None and session.requires_initial_file) or (
        reset is not None and reset != initial
    ):
        reasons.add("initial_evidence_mismatch")
    events = read_events(root) if "events.jsonl" in files else []
    evidence = Evidence(events)
    checks = _EpisodeChecks(root, records, evidence, files, session.video.pixel_changes)
    kinds = evidence.by_kind
    editor = (
        bool(kinds["editor_view"])
        or any(name.endswith("-raw.png") for name in files)
        or "structured_editor" in reasons
    )
    if not checks.recording_matches(session.video, editor):
        reasons.add("unmatched_video_pts")
    if not checks.complete_log(events, session, len(result.steps)):
        reasons.add("incomplete_log")
    if not checks.captures_match(session.requires_tree_digests):
        reasons.add("incomplete_evidence")
    if records and not result.discarded:
        last = records[-1]
        endpoint = last.get("post", last["selected"])
        if not evidence.latest or not evidence.matches(endpoint, evidence.latest):
            reasons.add("transition_mismatch")
        elif (
            not editor
            and kinds["evaluation"]
            and not checks.unchanged(endpoint["pts"], kinds["evaluation"][0]["t"])
        ):
            # Also covers the last post-action state at the step limit.
            reasons.add("unverified_display_window")
    if initial and not result.discarded:
        from .start_evidence import verify_start

        if not verify_start(checks, initial):
            reasons.add("unverified_start")
    prompts = (
        (root / f"{i:02}.txt").read_text(encoding="utf8") for i in range(len(records))
    )
    if not verify_terminal(evidence, files, result, goal=goal, prompts=prompts):
        reasons.add("unverified_terminal")
    if kinds["dispatch_unknown"] or kinds["dispatch_aborted"]:
        reasons.add("unconfirmed_dispatch")
    if kinds["repeat_blocked"]:
        reasons.add("repeat_touch")
    ids = [rec["request_id"] for rec in records if rec.get("request_id")]
    if len(set(ids)) != len(ids):
        reasons.add("duplicate_request")
    if not verify_claims(records, evidence, root):
        reasons.add("invalid_touch_history")
    if editor:
        from .editor_audit import _audit_editor

        reasons.add("structured_editor")
        reasons.update(_audit_editor(checks))
    recipes = set()
    for i in range(len(records)):
        recipe = _verify_turn(session, result, checks, i, reasons)
        if recipe is not None:
            recipes.add(digest(encode(recipe)))
    if len(recipes) > 1:
        reasons.add("policy_changed")
    # A missing training trace need not invalidate an observed label. A broken
    # chain of observations, effects or terminal evidence always does.
    integrity_errors = reasons - eligibility_only
    if result.reward is not None and integrity_errors:
        raise ValueError(
            "Unverified episode evidence: " + ", ".join(sorted(integrity_errors))
        )
    cohort = {
        "goal": goal,
        "scenario": result.scenario,
        "initial": initial,
        "first": records[0]["inputs"] if records else None,
        "recipes": sorted(recipes),
    }
    reasons = tuple(sorted(reasons))
    slot = getattr(session, "group_slot", None)
    data = encode(
        {
            **({"slot": asdict(slot)} if slot is not None else {}),
            "episode_id": session.episode_id,
            "cohort": cohort,
            "files": files,
            "records": records,
            "native_score": result.native_score,
            **result.assessment(),
            "exclusions": reasons,
        }
    )
    with (root / "episode.json").open("xb") as f:
        f.write(data)
    return Admission(
        root, digest(data), digest(encode(cohort)), session.episode_id, reasons, slot
    )


def export_group(group, destination):
    """Publish a local index only after verifying all immutable episode artifacts."""
    if not group.trainable:
        raise ValueError(f"Excluded group {group.exclusions}")
    members = []
    for episode in group.episodes:
        audit = episode.admission
        path = audit.directory / "episode.json"
        data = path.read_bytes()
        if digest(data) != audit.checksum:
            raise ValueError("Episode manifest changed")
        manifest = json.loads(data)
        if (
            manifest["episode_id"] != audit.episode_id
            or audit.slot is None
            or manifest.get("slot") != asdict(audit.slot)
            or digest(encode(manifest["cohort"])) != audit.cohort
            or not manifest["files"].get("initial.json")
            or manifest["files"]["initial.json"] != manifest["cohort"]["initial"]
            or [r["request_id"] for r in manifest["records"]]
            != [s.output.request_id for s in episode.steps]
            or not all(_stable_until_handoff(r) for r in manifest["records"])
            or manifest["native_score"] != episode.native_score
            or any(manifest[k] != v for k, v in episode.assessment().items())
            or manifest["exclusions"]
        ):
            raise ValueError("Reward or admission mismatch")
        actual = artifact_digests(path.parent)
        if actual.keys() != manifest["files"].keys():
            raise ValueError("Artifact inventory changed")
        for name, expected in manifest["files"].items():
            if actual[name] != expected:
                raise ValueError(f"Artifact changed {name}")
        members.append({"manifest": str(path), "sha256": audit.checksum})
    destination = Path(destination)
    with NamedTemporaryFile(dir=destination.parent) as tmp:
        tmp.write(encode({"members": members}))
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, destination)
