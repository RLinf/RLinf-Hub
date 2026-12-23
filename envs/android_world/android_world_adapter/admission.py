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
import math
import os
from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from .observations import Evidence, indexed, read_forest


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
class Admission:
    directory: Path
    checksum: str
    cohort: str
    episode_id: str
    reasons: tuple[str, ...]


def protocol(trace, request_id, text, inputs):
    """Only the generating worker can attest to tokenization and behavior probabilities."""
    if (
        not isinstance(trace, dict)
        or not request_id
        or trace.get("request_id") != request_id
    ):
        return None
    if trace.get("input_sha256") != digest(encode(inputs)) or trace.get(
        "text_sha256"
    ) != digest(text.encode()):
        return None
    fields = ("policy", "tokenizer", "template", "processor", "decoding")
    if not all(isinstance(trace.get(k), str) and trace[k].strip() for k in fields):
        return None
    if type(trace.get("seed")) is not int or trace["seed"] < 0:
        return None
    for k in ("input_ids", "output_ids"):
        tokens = trace.get(k)
        if (
            not isinstance(tokens, list)
            or not tokens
            or not all(type(t) is int and t >= 0 for t in tokens)
        ):
            return None
    n = len(trace["output_ids"])
    mask, probs = trace.get("loss_mask"), trace.get("logprobs")
    if not all(isinstance(a, list) and len(a) == n for a in (mask, probs)):
        return None
    if not any(mask) or not all(type(x) is int and x in (0, 1) for x in mask):
        return None
    if not all(
        type(x) in (int, float) and -1e308 <= x <= 0 and math.isfinite(x) for x in probs
    ):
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


def check_evidence(events, record, index, files, root=None):
    """Verify ordering and both independent post-action observations."""
    selected = record["selected"]
    pre = record.get("pre")
    evidence = indexed(events)
    trees = evidence.trees
    if not evidence.valid or not evidence.confirms(selected, files, root):
        return False
    if not pre or pre["image"] not in files or pre["tree"] not in trees:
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
        or not (
            selected["verified"]
            <= request["t"]
            <= reply["t"]
            <= trees[pre["tree"]]["begin"]
            <= trees[pre["tree"]]["end"]
            <= validated["t"]
        )
    ):
        return False
    for event, fields in (
        (request, ("observation_id", "inputs", "selected")),
        (reply, ("text", "finish_reason", "request_id", "training_trace")),
        (validated, ("pre", "action")),
    ):
        if any(k not in event or encode(event[k]) != encode(record[k]) for k in fields):
            return False
    if record["action"]["type"] in ("completed", "unavailable"):
        return "action_id" not in record
    key = record.get("action_id")
    messages = evidence.actions[key]
    kinds = [e["event"] for e in messages]
    if (
        not key
        or key != record["observation_id"]
        or kinds != ["dispatch"] + ["adb"] * len(record["calls"]) + ["receipt"]
        or messages[0]["action"] != record["action"]["type"]
    ):
        return False
    taps = [c for c in record["calls"] if c["command"] == "tap"]
    action = record["action"]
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
    if not post or post["image"] not in files:
        return False
    # Both reads must independently preserve the same stable RGB frame.
    first_image = post.get("first_image")
    if (
        first_image != f"{index:02}-first-post.png"
        or post["image"] != f"{index:02}-post.png"
        or files.get(first_image) != files[post["image"]]
    ):
        return False
    a, b = post["first_tree"], post["tree"]
    if not evidence.confirms(post, files, root):
        return False
    reads = evidence.probes[index, "effect_read"]
    return (
        len(reads) >= 2
        and messages[-1]["calls"] == len(record["calls"])
        and validated["t"]
        <= messages[0]["t"]
        <= record["receipt"]
        <= messages[-1]["t"]
        <= trees[a]["begin"]
        <= trees[a]["end"]
        <= reads[-2]["t"]
        <= trees[b]["begin"]
        <= trees[b]["end"]
        <= reads[-1]["t"]
        <= post["verified"]
        and [e["tree"] for e in reads[-2:]] == [a, b]
        and all(
            record.get("effect") == {"verdict": e["verdict"], "evidence": e["evidence"]}
            for e in reads[-2:]
        )
    )


def recording_covers(path, events):
    """Check the encoder's microsecond PTS against every selected frame."""
    import av

    required = {int(e["pts"] * 1_000_000) for e in events if e["event"] == "selected"}
    if not required:
        return False
    last = -1
    try:
        with av.open(str(path)) as source:
            for packet in source.demux(video=0):
                if packet.pts is None:
                    continue
                stamp = round(packet.pts * packet.time_base * 1_000_000)
                if stamp <= last or packet.is_corrupt:
                    return False
                required.discard(stamp)
                last = stamp
    except (OSError, ValueError, IndexError, av.error.FFmpegError):
        return False
    return not required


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


def verify_terminal(events, files, result) -> bool:
    """Bind the label to both native reads and both independent task checks."""
    evidence = indexed(events)
    native = evidence.by_kind["native_read"]
    findings = evidence.by_kind["verifier_read"]
    decisions = evidence.by_kind["evaluation"]
    if (
        not evidence.latest
        or len(native) != 2
        or len(findings) != 2
        or len(decisions) != 1
    ):
        return False
    summary = decisions[0]
    try:
        return (
            evidence.latest["t"]
            <= native[0]["t"]
            < native[1]["t"]
            <= findings[0]["t"]
            < findings[1]["t"]
            <= summary["t"]
            and native[0]["tree"] != native[1]["tree"]
            and all(
                files[e["tree"]] == files[evidence.latest["tree"]]
                and prior["t"]
                <= evidence.trees[e["tree"]]["begin"]
                <= evidence.trees[e["tree"]]["end"]
                <= e["t"]
                and e["score"] == result.native_score
                for prior, e in zip((evidence.latest, native[0]), native, strict=True)
            )
            and all(e["outcome"] == result.outcome for e in findings)
            and findings[0]["facts"] == findings[1]["facts"]
            and findings[0]["clause"] == findings[1]["clause"]
            and all(
                summary[key] == getattr(result, key)
                for key in (
                    "label",
                    "outcome",
                    "termination",
                    "report_correct",
                    "reward",
                )
            )
        )
    except (KeyError, TypeError):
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
            capture = evidence.trees[tree]
            (event,) = [
                e for e in evidence.probes[index, "device_witness"] if e["tree"] == tree
            ]
            (probe,) = [
                e for e in evidence.probes[index, "effect_read"] if e["tree"] == tree
            ]
            proof = visual_candidate(
                Action(**record["action"]), before, state("post", tree, image)
            )
            if (
                not proof
                or not record["receipt"]
                <= capture["begin"]
                <= capture["end"]
                <= event["t"]
                <= probe["t"]
                <= record["post"]["verified"]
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


def _stable_until_handoff(record, pixel_changes=()):
    """Require a raw stream witness on the first mutation of each decision."""
    if not record.get("action"):
        return False
    if record["action"]["type"] in ("wait", "completed", "unavailable"):
        return True
    first = next((c for c in record.get("calls", ()) if c["actuation"]), None)
    if first is None:
        return False
    # A frame timestamped before send can finish decoding after the live
    # witness was taken. Check the completed stream after the reader joins.
    pos = bisect_right(pixel_changes, first["sent"])
    if pos and pixel_changes[pos - 1] > record["selected"]["pts"]:
        return False
    change = first.get("last_pixel_change")
    return (
        type(change) in (float, int)
        and 0 <= change <= record["selected"]["pts"] <= first["sent"]
    )


def _verify_turn(session, result, evidence, files, i, reasons):
    root = session.video.directory
    records = session.records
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
    if not record.get("action") or not record.get("pre"):
        reasons.add("incomplete_decision")
    for phase in ("selected", "pre", "post"):
        if phase in record and record[phase]["tree"] not in files:
            reasons.add("missing_tree")
    if (
        record.get("pre")
        and files.get(record["pre"]["image"]) != inputs["image"]
        and not session.recovered
    ):
        reasons.add("pre_dispatch_mismatch")
    if not hasattr(session.video, "pixel_changes") or not _stable_until_handoff(
        record, session.video.pixel_changes
    ):
        reasons.add("unverified_display_window")
    if not check_evidence(evidence, record, i, files, root):
        reasons.add("incomplete_evidence")
    if i and not result.discarded:
        prior = records[i - 1].get("post", {})
        if (
            prior.get("tree") != record["selected"]["tree"]
            or files.get(prior.get("image")) != inputs["image"]
        ):
            reasons.add("transition_mismatch")
    recipe = protocol(
        record.get("training_trace"),
        record.get("request_id"),
        record["text"],
        inputs,
    )
    if recipe is None or record["finish_reason"] != "stop":
        reasons.add("missing_or_invalid_generation")
        recipe = None
    if "action_id" in record:
        if not record.get("receipt") or f"{record['action_id']}.sending" not in files:
            reasons.add("missing_receipt")
        if getattr(
            session, "requires_initial_file", False
        ) and not verify_device_witnesses(record, i, evidence, root):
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
        if "post" not in record or not record.get("effect"):
            reasons.add("unverified_effect")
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
    if (
        not isinstance(session.initial_fingerprint, str)
        or not session.initial_fingerprint.strip()
    ):
        reasons.add("missing_initial_fingerprint")
    if not (root / "initial.json").is_file():
        reasons.add("missing_initial_file")
    eligibility_only = reasons.copy()
    eligibility_only.update(("missing_or_invalid_generation", "policy_changed"))
    records = session.records
    if not records or len(records) != len(result.steps) + len(result.discarded):
        reasons.add("incomplete_history")
    files = {p.name: file_digest(p) for p in root.iterdir() if p.is_file()}
    if not all(
        files.get(k) and (root / k).stat().st_size
        for k in ("screen.mp4", "events.jsonl")
    ):
        reasons.add("missing_recording")
    if (
        "initial.json" in files or getattr(session, "requires_initial_file", False)
    ) and (
        "initial.json" not in files
        or files["initial.json"] != session.initial_fingerprint
    ):
        reasons.add("initial_evidence_mismatch")
    events = (
        [json.loads(line) for line in (root / "events.jsonl").read_bytes().splitlines()]
        if "events.jsonl" in files
        else []
    )
    evidence = Evidence(events)
    if not recording_covers(root / "screen.mp4", evidence.by_kind["selected"]):
        reasons.add("unmatched_video_pts")
    kinds = evidence.by_kind
    if (
        not events
        or [e["event"] for e in events[-2:]] != ["evaluation", "record_end"]
        or len(kinds["request"]) != len(records)
        or len(kinds["reply"]) != len(records)
        or len(kinds["dispatch"]) != sum("action_id" in rec for rec in records)
        or any(e.get("episode_id") != session.episode_id for e in events)
    ):
        reasons.add("incomplete_log")
    if not evidence.captures_match(
        files, getattr(session, "requires_tree_digests", False)
    ):
        reasons.add("incomplete_evidence")
    if not verify_terminal(evidence, files, result):
        reasons.add("unverified_terminal")
    if kinds["dispatch_unknown"]:
        reasons.add("unconfirmed_dispatch")
    if kinds["repeat_blocked"]:
        reasons.add("repeat_touch")
    ids = [rec.get("request_id") for rec in records if rec.get("request_id")]
    if len(set(ids)) != len(ids):
        reasons.add("duplicate_request")
    if not verify_claims(records, evidence, root):
        reasons.add("invalid_touch_history")
    recipes = set()
    for i in range(len(records)):
        recipe = _verify_turn(session, result, evidence, files, i, reasons)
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
        "initial": session.initial_fingerprint,
        "first": records[0]["inputs"] if records else None,
        "recipes": sorted(recipes),
    }
    reasons = tuple(sorted(reasons))
    data = encode(
        {
            "episode_id": session.episode_id,
            "cohort": cohort,
            "files": files,
            "records": records,
            "native_score": result.native_score,
            "report_correct": result.report_correct,
            "label": result.label,
            "label_status": result.label_status,
            "outcome": result.outcome,
            "reward": result.reward,
            "termination": result.termination,
            "exclusions": reasons,
        }
    )
    (root / "episode.json").write_bytes(data)
    return Admission(
        root, digest(data), digest(encode(cohort)), session.episode_id, reasons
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
            or digest(encode(manifest["cohort"])) != audit.cohort
            or not manifest["files"].get("initial.json")
            or manifest["files"]["initial.json"] != manifest["cohort"]["initial"]
            or [r["request_id"] for r in manifest["records"]]
            != [s.output.request_id for s in episode.steps]
            or not all(_stable_until_handoff(r) for r in manifest["records"])
            or manifest["reward"] != episode.reward
            or manifest["exclusions"]
        ):
            raise ValueError("Reward or admission mismatch")
        for name, expected in manifest["files"].items():
            if file_digest(path.parent / name) != expected:
                raise ValueError(f"Artifact changed {name}")
        members.append({"manifest": str(path), "sha256": audit.checksum})
    destination = Path(destination)
    with NamedTemporaryFile(dir=destination.parent) as tmp:
        tmp.write(encode({"members": members}))
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, destination)
