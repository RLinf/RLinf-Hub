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

"""Causal MP4 replay against per-episode events.jsonl and numbered PNG inputs."""

import csv
import json
from pathlib import Path

import numpy as np

from .video import Selection, changed, thumbnail


def select(times, images, start, limit, policy, *, action=True):
    """First quiet interval, without consulting any frame later than the decision."""
    pos = int(np.searchsorted(times, start, side="right")) - 1
    if pos < 0 or start >= limit:
        return None
    initial = anchor = images[pos]
    motion = start
    for i in range(pos, len(times)):
        if times[i] > limit:
            break
        if changed(anchor, images[i]):
            anchor = images[i]
            motion = times[i]
        ready = policy.ready_at(
            start, motion, not action or changed(initial, images[i])
        )
        if ready <= limit and (i + 1 == len(times) or ready < times[i + 1]):
            return i, ready
    return None


def decode(root):
    import av

    times = []
    images = []
    with av.open(str(root / "screen.mp4")) as video:
        for frame in video.decode(video=0):
            times.append(float(frame.time))
            images.append(thumbnail(frame.to_ndarray(format="rgb24")))
    if not times or np.any(np.diff(times) < 0):
        raise ValueError(f"Broken video timestamps in {root}")
    times = np.asarray(times)
    return times, images


def replay(root, policy, offset, frames=None):
    from PIL import Image

    events = [
        json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()
    ]
    start_event = next(e for e in events if e["event"] == "record_start")
    origin = start_event.get("pts_origin", start_event["t"])
    if frames is None:
        frames = decode(root)
    video_times, images = frames
    times = video_times + offset

    def at(t):
        return images[max(0, int(np.searchsorted(times, t, side="right")) - 1)]

    last = None
    for i, e in enumerate(events):
        if e["event"] != "request":
            continue
        t = e["t"] - origin
        following = []
        for ev in events[i + 1 :]:
            if ev["event"] == "request":
                break
            following.append(ev)
        reply = next(x for x in following if x["event"] == "reply")
        dispatch = next((x for x in following if x["event"] == "dispatch"), None)
        reporting = json.loads(reply["text"])["type"] in ("completed", "unavailable")
        end = reply["t"] - origin
        cutoff = min(times[-1], end)
        with Image.open(root / f"{e['frame']:02}.png") as im:
            original = thumbnail(np.asarray(im.convert("RGB")))
        row = {
            "episode": "/".join(root.parts[-4:]),
            "frame": e["frame"],
            "offset": offset,
            "old_request": round(t, 3),
            "reply": round(end, 3),
            "sent": bool(dispatch),
            "stale": not dispatch and not reporting,
            "origin": "reset" if last is None else last[0],
            "candidate": None,
            "pts": None,
            "lead": None,
            "like_input": None,
            "stable_to_reply": None,
            "old_visible_change": None,
            "body_restored": None,
            "old_video_stable": None,
            "action_at": None,
        }
        if last is not None:
            kind, start = last
            row["action_at"] = round(start, 3)
            # A replan starts after the old reply. No new touch is assumed.
            pick = select(
                times,
                images,
                start,
                min(t, times[-1]),
                policy,
                action=kind == "dispatch",
            )
            if pick:
                j, ready = pick
                row.update(
                    candidate=round(ready, 3),
                    pts=round(times[j], 3),
                    lead=round(t - ready, 3),
                    like_input=not changed(original, images[j]),
                )
                simulated = ready + end - t
                if simulated <= times[-1]:
                    row["stable_to_reply"] = not changed(images[j], at(simulated))
        if t <= cutoff and end <= times[-1]:
            row["old_visible_change"] = changed(original, at(end))
            row["old_video_stable"] = not changed(at(t), at(end))
        if row["stale"]:
            # Diagnostic only. Never reuse an old action from a visual match alone.
            stop = next(
                (
                    v["t"] - origin
                    for v in events[i + 1 :]
                    if v["event"] in ("request", "dispatch", "record_end")
                ),
                times[-1],
            )
            stop = min(stop, end + 2, times[-1])
            if stop >= end + policy.quiet:
                row["body_restored"] = False
                since = None
                for k in np.arange(end, stop + 0.0001, 0.05):
                    if changed(original, at(k)):
                        since = None
                    else:
                        if since is None:
                            since = k
                        if k - since >= policy.quiet - 1e-6:
                            row["body_restored"] = True
                            break
        yield row
        last = ("dispatch", dispatch["t"] - origin) if dispatch else ("replan", end)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--offset", type=float, default=0.0)
    args = parser.parse_args()
    rows = [
        r
        for base in args.roots
        for mp4 in sorted(base.glob("*/*/screen.mp4"))
        for r in replay(mp4.parent, Selection(), args.offset)
    ]
    if not rows:
        raise ValueError("No model requests found")
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
