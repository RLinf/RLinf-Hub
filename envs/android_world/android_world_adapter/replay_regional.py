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

"""Replay normalized JSON tap proposals from a private event archive, without ADB."""

import argparse
import json
from pathlib import Path

from .regional import tap_region, tap_veto
from .sampling import Action, normalize_action, parse_json
from .touch import owner_at


def _tree(root, path):
    from android_env.proto.a11y.android_accessibility_forest_pb2 import (
        AndroidAccessibilityForest,
    )
    from google.protobuf.json_format import Parse

    if Path(path).name != path:
        raise ValueError("Expected a local tree filename")
    return Parse((root / path).read_text(), AndroidAccessibilityForest())


def replay(root: Path, threshold: int = 32) -> list[dict]:
    """Report candidates up to the original veto only. No live evidence is imputed."""
    import av
    from PIL import Image

    events = [
        json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()
    ]
    if len({e["episode_id"] for e in events}) != 1:
        raise ValueError("Mixed or missing episode")
    results = []
    touches = {}
    requests = {}
    replies = {}
    receipts = set()
    effects = {}
    confirmed = set()
    for i, event in enumerate(events):
        if event["event"] == "request":
            frame = event["frame"]
            if frame in requests or event["observation_id"] in requests.values():
                raise ValueError("Duplicate observation")
            requests[frame] = event["observation_id"]
        if event["event"] == "reply":
            if event["frame"] in replies:
                raise ValueError("Duplicate reply")
            replies[event["frame"]] = event.get("request_id")
        if event["event"] == "receipt":
            if event["action_id"] in receipts:
                raise ValueError("Duplicate receipt")
            receipts.add(event["action_id"])
        if (
            event["event"] == "effect_read"
            and event.get("evidence")
            and requests.get(event["frame"]) in receipts
        ):
            effects[event["frame"], event["tree"]] = event["evidence"]
        if event["event"] == "selected" and requests:
            k = max(requests)
            pair = [
                effects.get((k, event.get(name))) for name in ("first_tree", "tree")
            ]
            if pair[0] and pair[0] == pair[1] and event["first_tree"] != event["tree"]:
                confirmed.add(k)
        if event["event"] == "touch_claim":
            action = next(
                e["action"]
                for e in reversed(events[:i])
                if e["event"] == "validated" and e["frame"] == event["frame"]
            )
            owner = owner_at(_tree(root, event["tree"]), Action(**action))
            if owner is None:
                raise ValueError("Unresolved earlier touch")
            touches[event["frame"]] = owner
        if event["event"] != "stale":
            continue
        j = event["frame"]
        (request,) = [
            q for q in events[:i] if q["event"] == "request" and q["frame"] == j
        ]
        (reply,) = [q for q in events[:i] if q["event"] == "reply" and q["frame"] == j]
        row = {"step": j + 1, "original": event["reason"], "verdict": "insufficient"}
        results.append(row)
        proposal = parse_json(reply["text"])
        if (
            not isinstance(proposal, dict)
            or proposal.get("type") != "click"
            or reply.get("finish_reason") != "stop"
        ):
            continue
        with Image.open(root / f"{j:02}.png") as image:
            size = image.size
        action = normalize_action(proposal, size, normalized=True, allowed_apps=())
        selected = request["selected"]
        trees = [
            e
            for e in events[:i]
            if e["event"] == "tree"
            and e["phase"] == "pre_dispatch"
            and e["begin"] >= reply["t"]
            and e["end"] <= event["t"]
        ]
        if (
            not trees
            or not selected["pts"] <= request["t"] <= reply["t"] <= event["t"]
            or event["t"] - reply["t"] > 3.5
        ):
            continue
        if any(
            e["event"] == "dispatch" and e["action_id"] == request["observation_id"]
            for e in events
        ):
            row["verdict"] = "already_dispatched"
            continue
        # Missing prior touch claims would make a repeated click look fresh.
        prior_taps = [
            e
            for e in events[:i]
            if e["event"] == "dispatch"
            and e["action"] in ("click", "long_press", "double_tap")
        ]
        if len(prior_taps) != len(touches):
            continue
        ids = tuple(replies.get(k) for k in range(j + 1))
        original = _tree(root, selected["tree"])
        veto = tap_veto(original, action, touches, ids, frozenset(confirmed))
        if veto:
            row["verdict"] = veto
            continue
        checks = [_tree(root, e["path"]) for e in trees]
        region = tap_region(original, checks, action, size)
        if not region:
            row["verdict"] = "control_conflict"
            continue
        row.update(
            point=[action.x, action.y],
            passive=region.passive,
            transient=region.transient,
            checks=len(checks),
        )
        lo = int(selected["pts"] * 1e6)
        required = {int(e["video_pts"] * 1e6) for e in trees}
        if min(required) < lo or max(required) > int(event["t"] * 1e6):
            continue
        frames = {}
        with av.open(str(root / "screen.mp4")) as src:
            for frame in src.decode(video=0):
                pts = round(frame.pts * frame.time_base * 1e6)
                if pts < lo:
                    continue
                if pts > max(required):
                    break
                if (frame.width, frame.height) != size or (not frames and pts != lo):
                    break
                rgb = frame.to_ndarray(format="rgb24")
                if pts == lo:
                    base = rgb
                frames[pts] = region.compare(base, rgb, threshold=threshold)
        row["frames_us"] = frames
        if not required <= frames.keys() or lo not in frames:
            continue
        changes = set(frames.values())
        if changes - {"same", "passive", "transient"}:
            row["verdict"] = "visual_conflict"
        elif frames[max(required)] == "transient":
            row["verdict"] = "still_moving"
        elif changes != {"same"}:
            row["verdict"] = "needs_live_pair"
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument(
        "--threshold", type=int, default=32, choices=range(1, 256), metavar="1..255"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            [
                {
                    "directory": str(p),
                    "threshold": args.threshold,
                    "results": replay(p, args.threshold),
                }
                for p in args.directories
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
