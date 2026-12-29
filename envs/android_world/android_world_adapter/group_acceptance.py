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

"""Read-only fixed-slot audit of archived AndroidWorld runs. Never exports samples."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def require(condition, where):
    if not condition:
        raise ValueError(f"Inconsistent evidence at {where}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(root, name):
    p = root / (name + ".json")
    require(digest(p) == (root / (name + ".sha256")).read_text().split()[0], p)
    return json.loads(p.read_bytes())


def media(d, e, seen, hashes):
    import av

    if not (d / "events.jsonl").exists():
        require(not e.get("requests") and not e.get("trees") and not e["eligible"], d)
        return 0, 0
    events = list(map(json.loads, (d / "events.jsonl").read_bytes().splitlines()))
    ids = {x["episode_id"] for x in events}
    require(len(ids) == 1 and not ids.intersection(seen), d)
    seen.update(ids)
    pts = set()
    if (d / "screen.mp4").exists():
        with av.open(str(d / "screen.mp4")) as c:
            c.streams.video[0].thread_count = 2
            for f in c.decode(video=0):
                stamp = round(f.pts * f.time_base * 1000000)
                require(stamp not in pts, d)
                pts.add(stamp)
    trees = set()
    for x in events:
        if x["event"] == "tree":
            p = d / x["path"]
            require(
                digest(p)
                == x.get("sha256", hashes.get(str(p.relative_to(d.parents[2]))))
                and isinstance(json.loads(p.read_bytes()), dict)
                and int(x["video_pts"] * 1e6) in pts,
                p,
            )
            trees.add(x["path"])
        elif x["event"] == "request":
            s = x["selected"]
            require(
                s["tree"] in trees
                and int(s["pts"] * 1e6) in pts
                and digest(d / f"{x['frame']:02}.png") == x["inputs"]["image"],
                d,
            )
        elif x["event"] == "reply":
            rid = x["request_id"]
            require(rid and rid not in seen, d)
            seen.add(rid)
    counts = Counter(x["event"] for x in events)
    require(
        len(pts) == e["decoded_frames"]
        and counts["tree"] == e["trees"]
        and counts["request"] == counts["reply"] == e["requests"],
        d,
    )
    return len(pts), counts["tree"]


def summarize(rows, trainable):
    n = len(rows)
    negatives = [x for x in rows if x["reference_reward"] == 0]
    half = n // 2
    require(
        n >= 2 and len({x["id"] for x in rows}) == n, "missing or duplicate positions"
    )
    scores = [x["reward"] for x in rows if x["reward"] is not None]
    eligible = sum(x["eligible"] for x in rows)
    contrast = len(scores) == n and len(set(scores)) > 1
    require(not trainable or (contrast and eligible == n), rows[0]["id"])
    return {
        "planned": n,
        "attempted": sum(x["attempt"] for x in rows),
        "queried": sum(x["requests"] > 0 for x in rows),
        "scored": len(scores),
        "eligible": eligible,
        "complete": eligible == n,
        "contrast": contrast,
        "trainable": trainable,
        "negative": scores.count(0),
        "negative_kept": sum(x["reward"] == 0 and x["eligible"] for x in rows),
        "negative_admitted": scores.count(0) if trainable else 0,
        "unknown": n - len(scores),
        "early_queries": sum(x["requests"] > 0 for x in rows[: n // 2]),
        "late_queries": sum(x["requests"] > 0 for x in rows[n // 2 :]),
        "reference_negatives": len(negatives),
        "reference_correctly_scored": sum(x["reward"] == 0 for x in negatives),
        "reference_kept": sum(x["reward"] == 0 and x["eligible"] for x in negatives),
        "early_kept": sum(x["eligible"] for x in rows[:half]),
        "late_kept": sum(x["eligible"] for x in rows[half:]),
        "query_gap": sum(x["requests"] > 0 for x in rows[:half]) / half
        - sum(x["requests"] > 0 for x in rows[half:]) / (n - half),
        "losses": dict(Counter(x["reason"] for x in rows if not x["eligible"])),
    }


def audit(root):
    manifest = root / "SHA256SUMS"
    hashes = (
        {
            s.split(maxsplit=1)[1]: s.split()[0]
            for s in manifest.read_text().splitlines()
        }
        if manifest.exists()
        else {}
    )
    plan = checked(root, "registry")
    archive = json.loads((root / "audit.json").read_bytes())
    episodes = {e["id"]: e for e in archive["episodes"]}
    require(len(episodes) == len(archive["episodes"]), root)
    ref = checked(root, "reference") if (root / "reference.json").exists() else []
    labels = {x["id"]: x for x in ref}
    require(len(labels) == len(ref), root)
    slots = []
    groups = []
    seen = set()
    for g in plan["groups"]:
        folder = root / "runs" / g["name"]
        data = json.loads((folder / "summary.json").read_bytes())
        n = g["size"]
        actual = data["episodes"]
        require(
            n == data["size"]
            and len(actual) <= n
            and data["not_attempted"] == list(range(len(actual) + 1, n + 1)),
            folder,
        )
        require(data["trainable"] == archive["groups"][g["name"]]["trainable"], folder)
        rows = []
        for i in range(1, n + 1):
            key = f"G{g['group']}-{i:02}"
            e = episodes.pop(key, None)
            require((e is not None) == (i <= len(actual)), key)
            frames = trees = 0
            if e:
                a = actual[i - 1]
                require(
                    e["run"] == f"runs/{g['name']}/{i}"
                    and a["trainable"] == e["eligible"]
                    and all(
                        a[k] == e[k]
                        for k in ("status", "reward", "label", "exclusions")
                    ),
                    key,
                )
                frames, trees = media(folder / str(i), e, seen, hashes)
                require(
                    not e["eligible"]
                    or (
                        frames
                        and trees
                        and e["reward"] is not None
                        and not e["exclusions"]
                    ),
                    key,
                )
            item = e or {}
            reason = (
                "kept" if item.get("eligible") else item.get("label", "not_attempted")
            )
            if reason == "unresolved":
                reason = item["status"]
            if item.get("reward") is not None and not item["eligible"]:
                reason = "+".join(item["exclusions"])
            rows.append(
                {
                    "batch": root.name,
                    "id": key,
                    "task": g["name"],
                    "attempt": bool(e),
                    "requests": item.get("requests", 0),
                    "reward": item.get("reward"),
                    "eligible": item.get("eligible", False),
                    "reason": reason,
                    "reference_reward": labels.get(key, {}).get("reward"),
                    "reference": labels.get(key, {}).get("outcome"),
                    "frames": frames,
                    "trees": trees,
                    "trainable": data["trainable"],
                }
            )
        groups.append(
            dict(batch=root.name, task=g["name"], **summarize(rows, data["trainable"]))
        )
        slots.extend(rows)
    require(not episodes and len({r["id"] for r in slots}) == len(slots), root)
    return slots, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(len({r.name for r in args.runs}) == len(args.runs), "duplicate batch")
    slots = []
    groups = []
    for root in args.runs:
        s, g = audit(root)
        slots.extend(s)
        groups.extend(g)
        print(root.name, len(s), flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in [("slots", slots), ("groups", groups)]:
        with (args.out / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
