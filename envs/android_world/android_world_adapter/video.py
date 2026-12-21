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

"""Emulator video capture, monotonic MP4 timestamps and causal frame selection."""

import json
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path

import grpc
import numpy as np

from .action_region import Rule, delta, point, select
from .admission import Effect, claim, digest, encode, input_record
from .click_target import resolve_click
from .session import AndroidWorldSession
from .touch import TOUCH, owner_at, previous_touch


def same_context(left, right):
    def metadata(state):
        for w in state.forest.windows:
            copy = type(w)()
            copy.CopyFrom(w)
            copy.ClearField("tree")
            yield copy
            for node in w.tree.nodes:
                if node.is_focused:
                    yield node

    return list(metadata(left)) == list(metadata(right))


def region_image(rgb):
    import cv2

    return cv2.resize(rgb, (216, 480), interpolation=cv2.INTER_AREA)


def video_support(history, started, reply, ref, xy, rule):
    if not history or history[0][0] > started or history[-1][0] <= reply:
        return False
    return all(
        not rule.significant(delta(ref, img, xy, rule))
        for ts, img in history
        if ts >= started
    )


def tap(action, size):
    if action is None or action.type != "click":
        return None
    return {
        "type": "click",
        "x": ((action.x + 1) * 1000 - 1) // size[0],
        "y": ((action.y + 1) * 1000 - 1) // size[1],
    }


def thumbnail(rgb):
    """108 x 240, RGB. Only the settling heuristic ignores system bars."""
    import cv2

    return cv2.resize(rgb, (108, 240), interpolation=cv2.INTER_AREA)


def changed(a, b):
    """Detect local transitions even if most of the screen is unchanged."""
    delta = np.max(np.abs(a[12:-12].astype(np.int16) - b[12:-12]), axis=2)
    mask = delta > 32
    tiles = mask.reshape(18, 12, 9, 12).mean(axis=(1, 3))
    return bool(mask.mean() > 0.004 or tiles.max() > 0.12)


@dataclass(frozen=True)
class Selection:
    quiet: float = 0.6
    action_guard: float = 0.9
    unchanged_guard: float = 2.0

    def __post_init__(self):
        if not 0 < self.quiet <= self.action_guard <= self.unchanged_guard < 30:
            raise ValueError("Invalid video timing thresholds")

    def ready_at(self, start, last_change, responded):
        guard = self.action_guard if responded else self.unchanged_guard
        return max(start + guard, last_change + self.quiet)


class EmulatorVideo:
    """One reader per episode. Only the latest full RGB frame stays in memory."""

    def __init__(self, directory, port):
        self.directory = Path(directory)
        self.port = port
        self.cv = threading.Condition()
        self.history = deque(maxlen=480)
        self.latest = self.anchor = self.error = None
        self.last_change = self.origin = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"Video stream failed: {self.error}") from self.error

    def start(self):
        from android_env.proto import emulator_controller_pb2 as pb
        from android_env.proto import emulator_controller_pb2_grpc as rpc

        self.directory.mkdir(parents=True, exist_ok=False)
        self.channel = grpc.insecure_channel(
            f"127.0.0.1:{self.port}",
            options=[("grpc.max_receive_message_length", 32 << 20)],
        )
        stub = rpc.EmulatorControllerStub(self.channel)
        self.stream = stub.streamScreenshot(
            pb.ImageFormat(format=pb.ImageFormat.RGB888)
        )
        self.thread.start()
        with self.cv:
            if not self.cv.wait_for(lambda: self.latest is not None or self.error, 8):
                raise RuntimeError("No video frames")
            self.check()

    def _run(self):
        try:
            import av

            with av.open(str(self.directory / "screen.mp4"), "w") as mux:
                encoder = mux.add_stream("libx264", rate=15)
                encoder.options = {
                    "preset": "ultrafast",
                    "tune": "zerolatency",
                    "crf": "16",
                }
                unit = Fraction(1, 1000000)
                encoder.time_base = unit
                encoder.codec_context.time_base = unit

                def write(rgb, pts):
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    frame.pts = pts
                    frame.time_base = unit
                    mux.mux(encoder.encode(frame))

                last = -1
                try:
                    for msg in self.stream:
                        now = time.monotonic()
                        if self.stop.is_set():
                            break
                        w, h = msg.format.width, msg.format.height
                        if not msg.image or len(msg.image) != w * h * 3:
                            raise RuntimeError("Empty or invalid display")
                        if self.origin is None:
                            self.origin = now
                            encoder.width, encoder.height = w, h
                        if (w, h) != (encoder.width, encoder.height):
                            raise RuntimeError("Display dimensions changed")
                        pts = int((now - self.origin) * 1e6)
                        rgb = np.frombuffer(msg.image, np.uint8).reshape(h, w, 3)
                        thumb = thumbnail(rgb)
                        # Always keep the last frame of a burst, even at high FPS.
                        with self.cv:
                            if self.anchor is None or changed(self.anchor, thumb):
                                self.anchor = thumb
                                self.last_change = now
                            self.history.append((now, region_image(rgb)))
                            self.latest = (now, rgb, thumb)
                            self.cv.notify_all()
                        if pts > last:
                            write(rgb, pts)
                            last = pts
                except grpc.RpcError:
                    if not self.stop.is_set():
                        raise
                finally:
                    if last >= 0:
                        write(
                            rgb,
                            max(last + 1, int((time.monotonic() - self.origin) * 1e6)),
                        )
                        mux.mux(encoder.encode())
                if not self.stop.is_set():
                    raise RuntimeError("Video stream ended unexpectedly")
        except Exception as exc:  # noqa: BLE001 - propagate worker failures to the session
            with self.cv:
                self.error = exc
                self.cv.notify_all()

    def close(self):
        self.stop.set()
        if hasattr(self, "stream"):
            self.stream.cancel()
        if hasattr(self, "channel"):
            self.channel.close()
        if self.thread.ident is not None:
            self.thread.join(10)
            if self.thread.is_alive():
                raise RuntimeError("Video encoder did not stop")
        self.check()


class VideoSession(AndroidWorldSession):
    """Use with sample_trajectory or sample_group and a fresh recording path."""

    def __init__(
        self,
        env,
        task,
        *,
        directory,
        grpc_port,
        selection=Selection(),
        fingerprint=None,
    ):
        super().__init__(env, task, wait_to_stabilize=False)
        self.video = EmulatorVideo(directory, grpc_port)
        self.selection = selection
        self.episode_id = uuid.uuid4().hex
        self.records = []
        self.fingerprint = fingerprint
        self.initial_fingerprint = None
        self.recovered = False
        self.exclusions = set()
        self._armed = self._sending = None
        self._lease = None
        self._pending = False
        self.dispatch = None
        self.requests = 0
        self._check_forests = []
        self._touches = {}
        self.request_start = self.reply_time = None

    def __enter__(self):
        import fcntl

        try:
            # Cooperating local collectors share a per-emulator advisory lock.
            path = Path(tempfile.gettempdir()) / f"android-world-{self.video.port}.lock"
            self._lease = path.open("a")
            fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.video.start()
            self.log("record_start", host_ns=time.time_ns(), pts_origin=0)
        except Exception:
            self.close()
            raise
        return self

    def close(self):
        if self._closed:
            return
        try:
            try:
                if self.video.origin is not None:
                    self.log("record_end")
            finally:
                self.video.close()
        finally:
            try:
                super().close()
            finally:
                if self._lease is not None:
                    self._lease.close()

    def log(self, kind, **data):
        with (self.video.directory / "events.jsonl").open("a", encoding="utf8") as f:
            print(
                json.dumps(
                    dict(
                        event=kind,
                        episode_id=getattr(self, "episode_id", None),
                        t=time.monotonic() - self.video.origin,
                        wall_ns=time.time_ns(),
                        **data,
                    )
                ),
                file=f,
            )

    def capture_state(self, state, begin, phase):
        from google.protobuf.json_format import MessageToDict

        end = time.monotonic()
        if phase == "pre_dispatch" and self.request_start is not None:
            self._check_forests.append(state.forest)
        pts = self.video.latest[0] - self.video.origin
        name = f"tree-{time.monotonic_ns()}.json"
        (self.video.directory / name).write_text(
            json.dumps(
                MessageToDict(state.forest, preserving_proto_field_name=True),
                ensure_ascii=False,
            ),
            encoding="utf8",
        )
        self.last_tree = name
        self.log(
            "tree",
            phase=phase,
            path=name,
            begin=begin - self.video.origin,
            end=end - self.video.origin,
            video_pts=pts,
        )
        return state

    def _observe(self):
        begin = time.monotonic()
        return self.capture_state(super()._observe(), begin, "observe")

    def request_frame(self, png, prompt, frames=None):
        self.video.check()
        if self._pending or self._armed is not None:
            raise RuntimeError("Unconfirmed action")
        self._check_forests.clear()
        self.request_start = time.monotonic()
        self.reply_time = None
        n = self.requests
        (self.video.directory / f"{n:02}.png").write_bytes(png)
        (self.video.directory / f"{n:02}.txt").write_text(prompt, encoding="utf8")
        if frames is None and not self.records:
            # Manual replay scripts have no training path.
            self.log("request", frame=n)
            self.requests += 1
            return
        self.records.append(
            {
                "observation_id": f"{self.episode_id}-{n}",
                "selected": self.selected,
                "inputs": input_record(png, prompt, frames),
            }
        )
        self.log("request", frame=n, **self.records[-1])
        self.requests += 1

    def reply(self, output):
        fields = {
            "text": output.text,
            "request_id": output.request_id,
            "finish_reason": output.finish_reason,
        }
        self.records[-1].update(
            fields, training_trace=json.loads(encode(output.training_trace))
        )
        self.log(
            "reply",
            frame=self.requests - 1,
            **fields,
            training_trace=self.records[-1]["training_trace"],
        )

    def validate_target(self, expected, state, action):
        from .sampling import StaleObservation

        if not same_context(expected, state):
            raise StaleObservation("Window or focus changed")
        if action.type not in ("click", "double_tap", "long_press"):
            return
        original = resolve_click(expected.forest, action.x, action.y)
        if original is None or original != resolve_click(
            state.forest, action.x, action.y
        ):
            raise StaleObservation("Unresolved or changed touch target")

    def snapshot(self, state, phase):
        from PIL import Image

        name = f"{self.requests - 1:02}-{phase}.png"
        Image.fromarray(state.pixels).save(self.video.directory / name)
        return {"tree": self.last_tree, "image": name}

    def check_repeat(self, action, state):
        """Veto an already dispatched control, including replans and recovered taps."""
        if action.type not in TOUCH:
            return None
        owner = owner_at(state.forest, action)
        if owner is None:
            return None
        prior = previous_touch(self._touches, owner)
        if prior is not None:
            self.exclusions.add("repeat_touch")
            self.log(
                "repeat_blocked",
                frame=self.requests - 1,
                prior=prior,
                action=action.as_dict(),
                owner=asdict(owner),
            )
            raise RuntimeError(f"Repeated control from frame {prior}")
        return owner

    def prepare(self, action, before):
        record = self.records[-1]
        if self._pending or "action" in record:
            raise RuntimeError("Decision already consumed")
        owner = self.check_repeat(action, before)
        if action.type in TOUCH and not owner:
            raise RuntimeError("Unresolved control at dispatch")
        if owner:
            record["owner"] = asdict(owner)
        record.update(action=action.as_dict(), pre=self.snapshot(before, "pre"))
        if not action.terminal:
            record["action_id"] = record["observation_id"]
            self._armed = action
            self._validated = before
        self.log(
            "validated",
            frame=self.requests - 1,
            pre=record["pre"],
            action=record["action"],
        )

    def _step_call(self, execute, call, check):
        if self._sending is None:
            return super()._step_call(execute, call, check)
        record = self.records[-1]
        kind = call.WhichOneof("command")
        entry = {
            "command": kind,
            "call_sha256": digest(call.SerializeToString(deterministic=True)),
        }
        action = self._sending
        calls = record["calls"]
        if kind == "tap":
            entry.update(x=call.tap.x, y=call.tap.y)
            if (
                action.type not in ("click", "double_tap")
                or (action.x, action.y) != (call.tap.x, call.tap.y)
                or sum(c["command"] == "tap" for c in calls)
                >= (2 if action.type == "double_tap" else 1)
            ):
                raise RuntimeError("Unexpected tap or duplicate dispatch")
        generic = tuple(call.generic.args[:3]) if kind == "generic" else ()
        entry["actuation"] = kind in (
            "tap",
            "press_button",
            "start_activity",
            "input_text",
        ) or generic in (
            ("shell", "input", "swipe"),
            ("shell", "am", "start"),
            ("shell", "input", "keyevent"),
        )
        mutations = sum(c["actuation"] for c in calls)
        if entry["actuation"] and action.type != "input_text":
            budget = {"double_tap": 2, "wait": 0}.get(action.type, 1)
            if mutations >= budget:
                raise RuntimeError("Unexpected additional ADB actuation")
        if entry["actuation"] and not mutations:
            self.video.check()
            if not np.array_equal(self.video.latest[1], self._validated.pixels):
                raise RuntimeError("Display changed before ADB handoff")
            self.dispatch = time.monotonic()
        calls.append(entry)
        entry["sent"] = time.monotonic() - self.video.origin
        try:
            response = super()._step_call(execute, call, check)
            entry["ack"] = time.monotonic() - self.video.origin
            return response
        finally:
            self.log("adb", action_id=record["action_id"], **entry)

    def step(self, action):
        self.video.check()
        self.dispatch = time.monotonic()
        if not self.records:
            self.log("dispatch", action=action.action_type)
            return super().step(action)
        armed, self._armed = self._armed, None
        if self._pending or armed is None or armed.to_android_world() != action:
            raise RuntimeError("Missing or mismatched dispatch permit")
        record = self.records[-1]
        if armed.type in TOUCH:
            owner = self.check_repeat(armed, self._validated)
            if not owner or asdict(owner) != record["owner"]:
                raise RuntimeError("Control changed after validation")
            self._touches[self.requests - 1] = owner
            self.log(
                "touch_claim",
                frame=self.requests - 1,
                owner=record["owner"],
                tree=record["pre"]["tree"],
            )
        self._pending = True
        action_id = record["action_id"]
        claim(
            self.video.directory / f"{action_id}.sending",
            {"action": record["action"], "id": action_id},
        )
        self.log("dispatch", action=action.action_type, action_id=action_id)
        record["calls"] = []
        self._sending = armed
        try:
            transition = super().step(action)
            calls = record["calls"]
            taps = sum(c["command"] == "tap" for c in calls)
            expected = {"click": 1, "double_tap": 2}.get(armed.type, 0)
            if (
                taps != expected
                or (not any(c["actuation"] for c in calls)) != (armed.type == "wait")
                or any("ack" not in c for c in calls)
                or transition.action_error
            ):
                raise RuntimeError("Incomplete action receipt")
            record["receipt"] = time.monotonic() - self.video.origin
            self.log("receipt", action_id=action_id, calls=len(calls))
            return transition
        finally:
            self._sending = None
            if "receipt" not in record:
                self.log("dispatch_unknown", action_id=action_id)

    def recover_click(self, size, expected, action):
        """One bounded attempt, only after a pre-dispatch pixel rejection."""
        from .sampling import _live_state, same_windows

        started, reply = self.request_start, self.reply_time
        self.request_start = None
        target = tap(action, size)
        if (
            not target
            or started is None
            or reply is None
            or (self.dispatch is not None and self.dispatch >= started)
        ):
            return None
        xy = point(target)
        rule = Rule()
        ref = region_image(expected.pixels)

        def reject(reason):
            self.log("recovery_rejected", frame=self.requests - 1, reason=reason)

        owner = resolve_click(expected.forest, action.x, action.y)
        if owner is None:
            return reject("unresolved_target")
        self.log(
            "click_target",
            frame=self.requests - 1,
            window=owner.window,
            branch=owner.branch,
            hops=owner.hops,
            owner=owner.owner,
            bounds=owner.bounds,
        )
        if any(
            resolve_click(forest, action.x, action.y) != owner
            for forest in self._check_forests
        ):
            return reject("target_changed_during_rechecks")
        # Wait for actual stream evidence, never synthesize a duplicate frame.
        video = self.video
        limit = reply + 3.5
        with video.cv:
            while True:
                video.check()
                now = time.monotonic()
                if not video.history or video.history[0][0] > started:
                    return reject("history_gap")
                if now >= limit:
                    return reject(
                        "no_new_frame" if video.history[-1][0] <= reply else "timeout"
                    )
                if video.history[-1][0] > reply and now >= reply + rule.verify:
                    break
                video.cv.wait(min(0.1, limit - now))
        for i in range(2):
            if i:
                time.sleep(0.16)
            state = _live_state(self, size)
            if (
                not same_windows(state, expected)
                or not same_context(state, expected)
                or state.ui_elements != expected.ui_elements
            ):
                return reject("controls_changed")
            if resolve_click(state.forest, action.x, action.y) != owner:
                return reject("target_changed")
            current = region_image(state.pixels)
            if rule.significant(delta(ref, current, xy, rule)):
                return reject("visual_change")
            left, top, right, bottom = owner.bounds
            area = np.s_[max(0, top) : bottom, max(0, left) : right]
            if not state.pixels[area].size or not np.array_equal(
                state.pixels[area], expected.pixels[area]
            ):
                # Record extent for offline analysis. Never waive this veto.
                if state.pixels[area].size:
                    diff = np.any(state.pixels[area] != expected.pixels[area], axis=2)
                    ys, xs = np.where(diff)
                    self.log(
                        "owner_delta",
                        frame=self.requests - 1,
                        pixels=int(diff.sum()),
                        bounds=[
                            int(xs.min()) + left,
                            int(ys.min()) + top,
                            int(xs.max()) + left + 1,
                            int(ys.max()) + top + 1,
                        ],
                    )
                return reject("owner_pixels_changed")
        with video.cv:
            video.check()
            history = list(video.history)
        if time.monotonic() > limit:
            return reject("timeout")
        if not video_support(history, started, reply, ref, xy, rule):
            return reject("video_change_or_gap")
        if not np.array_equal(history[-1][1], current):
            return reject("stream_device_mismatch")
        self.log(
            "recovered", frame=self.requests - 1, pts=history[-1][0] - video.origin
        )
        return state

    def check_terminal_video(self, expected):
        with self.video.cv:
            self.video.check()
            if self.video.last_change > self.video.origin + self.selected[
                "verified"
            ] or not np.array_equal(self.video.latest[1], expected.pixels):
                raise RuntimeError("Display changed during terminal verification")

    def stable_score(self, expected, size):
        """Bracket native grading with fresh observations of the reported state."""
        from .sampling import _validate, same_observation, same_windows

        scores = []
        for i in range(2):
            if i:
                time.sleep(0.45)
            score = self.evaluate()
            live = self.refresh()
            _validate(live, size)
            self.check_terminal_video(expected)
            self.log("native_read", index=i, score=score, tree=self.last_tree)
            if (
                not same_windows(expected, live)
                or not same_observation(expected, live)
                or expected.forest != live.forest
            ):
                raise RuntimeError("Terminal observation drifted during scoring")
            scores.append(score)
        if scores[0] != scores[1]:
            raise RuntimeError("Native task score changed during verification")
        return scores[0]

    def _probe(self, policy, action, before, state):
        if before is None:
            return None
        if policy.effect is None:
            # Legacy callers can collect visible transitions for evaluation only.
            self.exclusions.add("missing_effect_probe")
            return None
        effect = policy.effect(self, action, before, state)
        if effect is not None and not isinstance(effect, Effect):
            raise TypeError("Invalid effect probe")
        self.log(
            "effect_read",
            tree=self.last_tree,
            frame=self.requests - 1,
            verdict=effect.verdict if effect else "pending",
            evidence=effect.evidence if effect else None,
        )
        return effect

    def select_frame(self, size, before, policy, action=None):
        """A quiet candidate must still agree with a fresh device observation."""
        from .sampling import _validate, same_windows

        video = self.video
        start = self.dispatch if before is not None else time.monotonic()
        baseline = thumbnail(before.pixels) if before is not None else None
        target = tap(action, size) if before is not None else None
        rule = Rule(guard=self.selection.action_guard, quiet=self.selection.quiet)
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            with video.cv:
                video.check()
                ts, rgb, thumb = video.latest
                responded = baseline is None or changed(baseline, thumb)
                ready = self.selection.ready_at(start, video.last_change, responded)
                now = time.monotonic()
                if target:
                    history = list(video.history)
                    if not history or history[0][0] > start - rule.lookback:
                        raise RuntimeError("Video history does not cover dispatch")
                elif now < ready:
                    video.cv.wait(min(ready - now, deadline - now))
                    continue
            if target:
                times, images = zip(*history)
                # A verified small change or no-op can have a held video frame.
                if select(
                    times, images, start, now, target, rule, live=True
                ) is None and (
                    policy.effect is None
                    or now < self.selection.ready_at(start, video.last_change, False)
                ):
                    time.sleep(0.08)
                    continue
            state = self.refresh()
            _validate(state, size)
            # Never bind old controls to a different image or replay input.
            if np.array_equal(rgb, state.pixels) and (
                policy.ready is None or policy.ready(state)
            ):
                if (
                    before is not None
                    and policy.effect is None
                    and action.type != "wait"
                    and before.ui_elements == state.ui_elements
                    and same_context(before, state)
                ):
                    time.sleep(0.16)
                    continue
                first_tree = self.last_tree
                effect = self._probe(policy, action, before, state)
                if before is not None and policy.effect is not None and effect is None:
                    time.sleep(0.16)
                    continue
                if (
                    effect
                    and effect.verdict == "changed"
                    and (ts <= self.dispatch or np.array_equal(before.pixels, rgb))
                ):
                    # A frame held from before actuation is not evidence of change.
                    time.sleep(0.12)
                    continue
                # Accessibility may still describe the departing activity.
                time.sleep(0.16)
                latest = self.refresh()
                _validate(latest, size)
                if (
                    not same_windows(state, latest)
                    or not same_context(state, latest)
                    or (policy.ready is not None and not policy.ready(latest))
                    or state.ui_elements != latest.ui_elements
                    or not np.array_equal(rgb, latest.pixels)
                ):
                    continue
                if (
                    self._probe(policy, action, before, latest) != effect
                    or time.monotonic() > deadline
                ):
                    continue
                state = latest
                with video.cv:
                    video.check()
                    if (
                        not np.array_equal(video.latest[1], rgb)
                        or video.last_change > ts
                        or (
                            target
                            and any(
                                rule.significant(
                                    delta(images[-1], img, point(target), rule)
                                )
                                for stamp, img in video.history
                                if stamp > ts
                            )
                        )
                    ):
                        continue
                self._state = replace(state, pixels=rgb)
                self.selected = {
                    "pts": ts - video.origin,
                    "tree": self.last_tree,
                    "first_tree": first_tree,
                    "held": ts < start,
                    "verified": time.monotonic() - video.origin,
                }
                if before is not None and self.records:
                    record = self.records[-1]
                    record["post"] = dict(
                        self.selected, image=self.snapshot(state, "post")["image"]
                    )
                    if effect:
                        record["effect"] = {
                            "verdict": effect.verdict,
                            "evidence": effect.evidence,
                        }
                    self._pending = False
                self.log("selected", **self.selected)
                return self._state
            time.sleep(0.08)
        raise RuntimeError("No verified stable video frame within 12 seconds")
