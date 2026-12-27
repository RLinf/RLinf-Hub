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

import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import grpc
import numpy as np

from .action_region import Rule, delta, point, select
from .admission import Effect, claim, digest, encode, input_record
from .click_target import resolve_click
from .observations import same_context, same_controls
from .sampling import PassiveControlDrift, PixelMismatch, normalized_point
from .session import AndroidWorldSession, SessionFailure
from .touch import TOUCH, owner_at, previous_touch

# The local emulator timestamps frames on the host's Unix clock, in microseconds.
_CLOCK_TICK = max(time.get_clock_info("time").resolution, 1e-6)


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
    x, y = normalized_point((action.x, action.y), size)
    return {"type": "click", "x": x, "y": y}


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
    pixel_quiet: float = 1.2
    window_guard: float = 8.0
    search_timeout: float = 30.0
    post_search_timeout: float | None = None
    post_pixel_quiet: float | None = None

    def __post_init__(self):
        if not 0 < self.quiet <= self.action_guard <= self.unchanged_guard < 30:
            raise ValueError("Invalid video timing thresholds")
        timeout, quiet = self.observation_limits(after_action=True)
        if not (
            0
            < self.pixel_quiet
            <= quiet
            <= self.window_guard
            < self.search_timeout
            <= timeout
            <= 120
            and self.unchanged_guard < self.search_timeout
        ):
            raise ValueError("Invalid pixel stability budget")

    def observation_limits(self, after_action):
        timeout, quiet = self.search_timeout, self.pixel_quiet
        if after_action and self.post_search_timeout is not None:
            timeout = self.post_search_timeout
        if after_action and self.post_pixel_quiet is not None:
            quiet = self.post_pixel_quiet
        return timeout, quiet

    def ready_at(self, start, last_change, responded):
        guard = self.action_guard if responded else self.unchanged_guard
        return max(start + guard, last_change + self.quiet)


def retain_frame(history, stamp, image):
    """Keep a contiguous 90 s suffix plus its held predecessor, subject to the hard cap."""
    while len(history) > 1 and history[1][0] <= stamp - 90:
        history.popleft()
    if history and np.array_equal(history[-1][1], image):
        image = history[-1][1]
    history.append((stamp, image))


class EmulatorVideo:
    """One reader per episode. Only the latest full RGB frame stays in memory."""

    lossless = False

    def __init__(self, directory, port):
        self.directory = Path(directory)
        self.port = port
        self.cv = threading.Condition()
        self.history = deque(maxlen=1440)
        # Keep change times independently of the rolling thumbnail buffer.
        self.pixel_changes = []
        self.source_frames = []
        self.latest = self.anchor = self.error = None
        self.last_change = self.last_pixel_change = self.origin = None
        self.editor = self.editor_change = None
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

    @property
    def visible_change(self):
        return self.editor_change if self.editor is not None else self.last_pixel_change

    def same_pixels(self, a, b):
        if self.editor is None:
            return np.array_equal(a, b)
        return np.array_equal(self.editor.render(a), self.editor.render(b))

    def _publish(self, now, rgb):
        thumb = thumbnail(rgb)
        with self.cv:
            if self.anchor is None or changed(self.anchor, thumb):
                self.anchor = thumb
                self.last_change = now
            if self.latest is None or not np.array_equal(self.latest[1], rgb):
                self.last_pixel_change = now
                self.pixel_changes.append(now - self.origin)
                if self.editor is not None and not self.same_pixels(
                    self.latest[1], rgb
                ):
                    self.editor_change = now
            retain_frame(self.history, now, region_image(rgb))
            self.latest = (now, rgb, thumb)
            self.cv.notify_all()

    def source_windows(self):
        """Bound possible display changes on the recorder's monotonic timeline."""
        # The reader samples the wall clock second. Use the largest observed
        # offset plus one clock tick to avoid dating a late frame too recently.
        origin = max(
            (f["wall_ns"] / 1e9 - f["pts"] for f in self.source_frames), default=0
        )
        changes = set(self.pixel_changes)
        for previous, frame in pairwise(self.source_frames):
            gap = frame["seq"] != previous["seq"] + 1
            if gap or frame["pts"] in changes:
                # A missing frame could have changed the display and reverted it.
                first = previous if gap else frame
                yield first["timestamp_us"] / 1e6 - origin - _CLOCK_TICK, frame["pts"]

    def _encode_stream(self, mux):
        from av import VideoFrame

        encoder = mux.add_stream("libx264rgb" if self.lossless else "libx264", rate=15)
        encoder.options = {
            "preset": "ultrafast",
            "tune": "zerolatency",
            "crf": "0" if self.lossless else "16",
        }
        if self.lossless:
            encoder.pix_fmt = "rgb24"
            source = hashlib.sha256()
        unit = Fraction(1, 1000000)
        encoder.time_base = encoder.codec_context.time_base = unit

        def write(rgb, pts):
            if self.lossless:
                source.update(pts.to_bytes(8, "big"))
                source.update(rgb)
            frame = VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = pts
            frame.time_base = unit
            mux.mux(encoder.encode(frame))

        last = -1
        try:
            for msg in self.stream:
                now = time.perf_counter()
                wall_ns = time.time_ns()
                w, h = msg.format.width, msg.format.height
                if not msg.image or len(msg.image) != w * h * 3:
                    raise RuntimeError("Empty or invalid display")
                if self.origin is None:
                    self.origin = now
                    encoder.width, encoder.height = w, h
                if (w, h) != (encoder.width, encoder.height):
                    raise RuntimeError("Display dimensions changed")
                pts = int((now - self.origin) * 1e6)
                # A selected frame and its MP4 sample must share a unique timestamp.
                if pts <= last:
                    raise RuntimeError("Ambiguous video timestamp")
                if not 0 < msg.timestampUs <= wall_ns // 1000 + _CLOCK_TICK * 1e6:
                    raise RuntimeError("Invalid emulator frame time")
                if self.source_frames and (
                    msg.seq <= self.source_frames[-1]["seq"]
                    or msg.timestampUs < self.source_frames[-1]["timestamp_us"]
                ):
                    raise RuntimeError("Emulator frame order changed")
                self.source_frames.append(
                    {
                        "pts": now - self.origin,
                        "seq": msg.seq,
                        "timestamp_us": msg.timestampUs,
                        "wall_ns": wall_ns,
                    }
                )
                rgb = np.frombuffer(msg.image, np.uint8).reshape(h, w, 3)
                self._publish(now, rgb)
                write(rgb, pts)
                last = pts
        except grpc.RpcError:
            if not self.stop.is_set():
                raise
        finally:
            if last >= 0:
                end = int((time.perf_counter() - self.origin) * 1e6)
                write(rgb, max(last + 1, end))
                mux.mux(encoder.encode())
        if not self.stop.is_set():
            raise RuntimeError("Video stream ended unexpectedly")
        # The synthetic hold at the end of the MP4 is not a source frame.
        (self.directory / "screen.frames.json").write_bytes(encode(self.source_frames))
        if self.lossless:
            (self.directory / "screen.rgb.sha256").write_bytes(source.digest())

    def _run(self):
        try:
            import av

            with av.open(str(self.directory / "screen.mp4"), "w") as mux:
                self._encode_stream(mux)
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


class HandoffDrift(RuntimeError):
    """A device or video check vetoed the action before transport."""

    def __init__(self, drift: PixelMismatch | PassiveControlDrift):
        super().__init__(str(drift))
        self.drift = drift


class VideoSession(AndroidWorldSession):
    """Use with sample_trajectory or sample_group and a fresh recording path."""

    experimental_recheck = False
    structured_editor = False
    interaction = None
    requires_tree_digests = True
    requires_initial_file = False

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
        self.event_hash = hashlib.sha256()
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
        self._regional_reads = []
        self._touches = {}
        self.request_start = self.reply_time = None

    def __enter__(self):
        try:
            # Cooperating local collectors share a per-emulator advisory lock.
            path = Path(tempfile.gettempdir()) / f"android-world-{self.video.port}.lock"
            self._lease = path.open("a")
            if os.name == "nt":
                import msvcrt

                self._lease.seek(0)
                try:
                    msvcrt.locking(self._lease.fileno(), msvcrt.LK_NBLCK, 1)
                except PermissionError as exc:
                    raise BlockingIOError("Emulator already leased") from exc
            else:
                import fcntl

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
        with ExitStack() as cleanup:
            if self._lease is not None:
                cleanup.callback(self._lease.close)
            cleanup.callback(super().close)
            cleanup.callback(self.video.close)
            if self.video.origin is not None:
                self.log("record_end")

    def log(self, kind, **data):
        event = dict(
            event=kind,
            episode_id=getattr(self, "episode_id", None),
            t=time.perf_counter() - self.video.origin,
            wall_ns=time.time_ns(),
            **data,
        )
        line = (json.dumps(event) + "\n").encode()
        with (self.video.directory / "events.jsonl").open("ab") as f:
            f.write(line)
        self.event_hash.update(line)

    def capture_state(self, state, begin, phase):
        from google.protobuf.json_format import MessageToDict

        end = time.perf_counter()
        if phase == "pre_dispatch" and self.request_start is not None:
            self._check_forests.append(state.forest)
            if self.experimental_recheck:
                self._regional_reads.append(state.pixels.copy())
        pts = self.video.latest[0] - self.video.origin
        name = f"tree-{time.monotonic_ns()}-{uuid.uuid4().hex}.json"
        payload = json.dumps(
            MessageToDict(state.forest, preserving_proto_field_name=True),
            ensure_ascii=False,
        ).encode()
        (self.video.directory / name).write_bytes(payload)
        self.last_tree = name
        self.log(
            "tree",
            phase=phase,
            path=name,
            sha256=digest(payload),
            begin=begin - self.video.origin,
            end=end - self.video.origin,
            video_pts=pts,
        )
        return state

    def _observe(self):
        begin = time.perf_counter()
        return self.capture_state(super()._observe(), begin, "observe")

    def verify_start(self):
        """Cold devices recheck external conditions before a first-step request."""

    def request_frame(self, png, prompt, frames=None):
        self.video.check()
        if self._pending or self._armed is not None:
            raise RuntimeError("Unconfirmed action")
        self._check_forests.clear()
        self._regional_reads.clear()
        self.request_start = time.perf_counter()
        self.reply_time = None
        n = self.requests
        (self.video.directory / f"{n:02}.png").write_bytes(png)
        (self.video.directory / f"{n:02}.txt").write_bytes(prompt.encode("utf8"))
        if frames is None and not self.records:
            # Manual replay scripts have no training path.
            self.log("request", frame=n)
        else:
            record = {
                "observation_id": f"{self.episode_id}-{n}",
                "selected": self.selected,
                "inputs": input_record(png, prompt, frames),
            }
            self.records.append(record)
            self.log("request", frame=n, **record)
        self.requests += 1

    def reply(self, output):
        fields = {
            "text": output.text,
            "request_id": output.request_id,
            "finish_reason": output.finish_reason,
            "training_trace": json.loads(encode(output.training_trace)),
        }
        self.records[-1].update(fields)
        self.log("reply", frame=self.requests - 1, **fields)

    def editor_input(self, state, prompt):
        from PIL import Image

        view = self.video.editor
        if view is None:
            return state.pixels, prompt
        name = f"{self.requests:02}-raw.png"
        Image.fromarray(state.pixels).save(self.video.directory / name)
        payload = view.payload()
        self.log(
            "editor_view",
            frame=self.requests,
            tree=self.selected["tree"],
            raw=name,
            view=payload,
        )
        prompt += self.interaction.EDITOR_PREFIX + encode(payload).decode()
        return view.render(state.pixels), prompt

    def _editor_matches(self, state):
        if not self.structured_editor:
            return True
        view = self.video.editor
        return self.interaction.EditorView.read(state) == view and (
            view is None or view.editor.confirmed(self)
        )

    def validate_target(self, expected, state, action):
        from .sampling import StaleObservation

        if not self._editor_matches(state) or not same_context(expected, state):
            raise StaleObservation("Window or focus changed")
        if (
            self.interaction
            and not action.terminal
            and action.type in self.interaction.EXTRA
        ):
            self.interaction.validate(expected, state, action, session=self)

    def snapshot(self, state, phase):
        from PIL import Image

        name = f"{self.requests - 1:02}-{phase}.png"
        Image.fromarray(state.pixels).save(self.video.directory / name)
        return {"tree": self.last_tree, "image": name}

    def _execute_action(self, action):
        kind = action.action_type
        extra = self.interaction and kind in self.interaction.EXTRA
        if extra or (self.requires_initial_file and kind in TOUCH):
            from android_world.env import actuation

            from .sampling import validate_dispatch_state

            # Validate the same final read that the native executor will use.
            size = self._validated.pixels.shape[1::-1]
            try:
                live, _ = validate_dispatch_state(
                    self,
                    size,
                    expected=self._validated,
                    action=self._sending,
                    pixel_rechecks=0,
                )
            except (PixelMismatch, PassiveControlDrift) as exc:
                # The intent exists, but we have not entered either executor.
                raise HandoffDrift(exc) from exc
            if extra:
                return self.interaction.execute(
                    self.env.controller, live, self._sending
                )
            actuation.execute_adb_action(
                action, live.ui_elements, size, self.env.controller
            )
        elif kind == "open_app" and self.records:
            from android_world.env import adb_utils

            adb_utils.start_activity(
                self.records[-1]["component"], [], self.env.controller, timeout_sec=30
            )
        else:
            super()._execute_action(action)

    def prepare(self, action, before):
        record = self.records[-1]
        if self._pending or "action" in record:
            raise RuntimeError("Decision already consumed")
        if self.requires_initial_file and action.type == "double_tap":
            raise ValueError("Cannot verify the second tap on a changing screen")
        if action.type == "open_app":
            from .device_evidence import launch_activity

            params = getattr(self.task, "params", {})
            bound = str(params.get("app", "")).casefold() == action.app_name.casefold()
            component = launch_activity(
                action.app_name, params.get("package") if bound else None
            )
            if not component or (
                bound and getattr(self.task, "available", None) is False
            ):
                self.log(
                    "launch_unresolved", frame=self.requests - 1, app=action.app_name
                )
                raise RuntimeError(
                    "No verified application component for requested app"
                )
            record["component"] = component
        owner = owner_at(before.forest, action)
        if action.type in TOUCH and not owner:
            raise RuntimeError("Unresolved control at dispatch")
        if owner:
            record["owner"] = asdict(owner)
        if self.interaction and action.type in self.interaction.EXTRA:
            self.exclusions.add("experimental_actions")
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
            ("shell", "input", "draganddrop"),
            ("shell", "input", "keycombination"),
            ("shell", "am", "start"),
            ("shell", "input", "keyevent"),
        )
        mutations = sum(c["actuation"] for c in calls)
        # Only the legacy evaluation helper sends Enter as a second request.
        if entry["actuation"] and (self.interaction or action.type != "input_text"):
            budget = {"double_tap": 2, "wait": 0}.get(action.type, 1)
            if mutations >= budget:
                raise RuntimeError("Unexpected additional ADB actuation")
        if entry["actuation"] and not mutations:
            # Preserve intervening changes even when the display returned to
            # the validated pixels. This witness is for training admission only.
            with self.video.cv:
                self.video.check()
                if not self.video.same_pixels(
                    self.video.latest[1], self._validated.pixels
                ) or (
                    self.video.editor is not None
                    and self.video.editor_change
                    > self.video.origin + self.selected["verified"]
                ):
                    raise HandoffDrift(
                        PixelMismatch("Display changed before ADB handoff")
                    )
                stamp = self.video.last_pixel_change
                if stamp is not None:
                    entry["last_pixel_change"] = stamp - self.video.origin
                self.dispatch = time.perf_counter()
        calls.append(entry)
        entry["sent"] = time.perf_counter() - self.video.origin
        try:
            response = super()._step_call(execute, call, check)
            entry["ack"] = time.perf_counter() - self.video.origin
            return response
        finally:
            self.log("adb", action_id=record["action_id"], **entry)

    def step(self, action):
        self.video.check()
        self.dispatch = time.perf_counter()
        if not self.records:
            self.log("dispatch", action=action.action_type)
            return super().step(action)
        armed, self._armed = self._armed, None
        if self._pending or armed is None or armed.to_android_world() != action:
            raise RuntimeError("Missing or mismatched dispatch permit")
        record = self.records[-1]
        if armed.type in TOUCH:
            owner = owner_at(self._validated.forest, armed)
            if not owner or asdict(owner) != record["owner"]:
                raise RuntimeError("Control changed after validation")
            # A new decision can intentionally target the same control. Record
            # the overlap for audit, but enforce exactly-once per decision.
            prior = previous_touch(self._touches, owner)
            self._touches[self.requests - 1] = owner
            self.log(
                "touch_claim",
                prior=prior,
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
        failure = "dispatch_unknown"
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
            record["receipt"] = time.perf_counter() - self.video.origin
            self.log("receipt", action_id=action_id, calls=len(calls))
            return transition
        except SessionFailure as exc:
            if (
                isinstance(exc.__cause__, HandoffDrift)
                and not record["calls"]
                and not self.exclusions
                and self.video.editor is None
            ):
                failure = "dispatch_aborted"
                raise exc.__cause__ from None
            raise
        finally:
            self._sending = None
            if "receipt" not in record:
                self.log(failure, action_id=action_id)

    def _consume_reply(self):
        """Both recovery modes get at most one attempt before dispatch."""
        started, self.request_start = self.request_start, None
        if (
            started is not None
            and self.dispatch is not None
            and self.dispatch >= started
        ):
            return None, None
        return started, self.reply_time

    def recover_undispatched(self, size, expected, action, error, budget):
        """Route a stale decision to the one applicable mode, without dispatching."""
        from .sampling import ControlMismatch, PixelMismatch

        self.log("stale", frame=self.requests - 1, reason=str(error))
        if not budget:
            return None
        if self.requires_initial_file:
            if not (
                self.experimental_recheck
                and action.type == "click"
                and isinstance(error, (ControlMismatch, PixelMismatch))
            ):
                return None
            live = self.recheck_experimental_tap(size, expected, action)
            checks = len(self._check_forests) + 1
        elif isinstance(error, PixelMismatch):
            live = self.recover_click(size, expected, action)
            checks = budget + 2
        else:
            return None
        return (live, checks) if live is not None else None

    def _recovery_reads(self, size):
        from .sampling import _live_state

        yield _live_state(self, size)
        time.sleep(0.16)
        yield _live_state(self, size)

    def _finish_recovery(self, state, *, experimental=False, **data):
        self.recovered = True
        if experimental:
            self.exclusions.add("experimental_recheck")
        self.log(
            "regional_recheck" if experimental else "recovered",
            frame=self.requests - 1,
            **data,
        )
        return state

    def recheck_experimental_tap(self, size, expected, action):
        """Revalidate one undispatched proposal on a disposable experiment device."""
        from .regional import RECHECK_SECONDS, tap_region, tap_veto
        from .sampling import same_observation

        video = self.video
        started, reply = self._consume_reply()

        def reject(reason):
            if self.records:
                self.records[-1]["regional_rejection"] = reason
            self.log("regional_rejected", frame=self.requests - 1, reason=reason)

        if (
            started is None
            or reply is None
            or not self._regional_reads
            or self._pending
            or self._armed is not None
            or self._sending is not None
            or "action_id" in self.records[-1]
        ):
            return reject("missing_or_consumed")
        confirmed = frozenset(
            i
            for i, r in enumerate(self.records[:-1])
            if r.get("action_id") == r.get("observation_id")
            and r.get("action_id")
            and "receipt" in r
            and r.get("post")
            and r.get("effect")
        )
        veto = tap_veto(
            expected.forest,
            action,
            self._touches,
            tuple(r.get("request_id") for r in self.records),
            confirmed,
        )
        if veto:
            return reject(veto)
        selected = video.origin + self.selected["pts"]
        if (
            not selected <= started <= reply
            or time.perf_counter() > reply + RECHECK_SECONDS
        ):
            return reject("timing")
        region = tap_region(expected.forest, self._check_forests, action, size)
        if region is None:
            return reject("controls")
        reasons = [region.compare(expected.pixels, rgb) for rgb in self._regional_reads]
        changes = set(reasons)
        if changes == {"same"} or not changes <= {"same", "passive", "transient"}:
            return reject("unexplained_change")
        # Never dispatch on a persistent scroll indicator, even outside the tap.
        pair = []
        for i, state in enumerate(self._recovery_reads(size)):
            with video.cv:
                video.check()
                aligned = np.array_equal(video.latest[1], state.pixels)
            match = region.compare(expected.pixels, state.pixels)
            same_tree = state.forest == self._check_forests[0]
            self.log(
                "regional_read",
                frame=self.requests - 1,
                aligned=aligned,
                same_tree=same_tree,
                pixels=match,
                **self.snapshot(state, f"regional-{i}"),
            )
            if not same_tree or match not in ("same", "passive"):
                return reject("changed_on_probe")
            if not aligned:
                return reject("stream_device_mismatch")
            pair.append(state)
        if not same_observation(*pair):
            return reject("unstable")
        with video.cv:
            video.check()
            history = list(video.history)
        if (
            not history
            or history[0][0] > selected + 1e-6
            or not any(abs(t - selected) <= 1e-6 for t, _ in history)
        ):
            return reject("history_gap")
        ref = region_image(expected.pixels)
        if any(
            region.compare(ref, img) not in ("same", "transient", "passive")
            for t, img in history
            if t >= selected - 1e-6
        ):
            return reject("video_conflict")
        with video.cv:
            video.check()
            if (
                video.latest[0] != history[-1][0]
                or time.perf_counter() > reply + RECHECK_SECONDS
                or not np.array_equal(video.latest[1], state.pixels)
            ):
                return reject("stream_advanced_or_timeout")
        return self._finish_recovery(
            state,
            experimental=True,
            changes=reasons,
            passive=region.passive,
            transient=region.transient,
        )

    def recover_click(self, size, expected, action):
        """One bounded attempt, only after a pre-dispatch pixel rejection."""

        started, reply = self._consume_reply()
        target = tap(action, size)
        if not target or started is None or reply is None:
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
                now = time.perf_counter()
                if not video.history or video.history[0][0] > started:
                    return reject("history_gap")
                if now >= limit:
                    return reject(
                        "no_new_frame" if video.history[-1][0] <= reply else "timeout"
                    )
                if video.history[-1][0] > reply and now >= reply + rule.verify:
                    break
                video.cv.wait(min(0.1, limit - now))
        for state in self._recovery_reads(size):
            if not same_controls(state, expected):
                return reject("controls_changed")
            if resolve_click(state.forest, action.x, action.y) != owner:
                return reject("target_changed")
            current = region_image(state.pixels)
            if rule.significant(delta(ref, current, xy, rule)):
                return reject("visual_change")
            left, top, right, bottom = owner.bounds
            area = np.s_[max(0, top) : bottom, max(0, left) : right]
            if not state.pixels[area].size:
                return reject("owner_pixels_changed")
            ys, xs = np.where(
                np.any(state.pixels[area] != expected.pixels[area], axis=2)
            )
            if xs.size:
                self.log(
                    "owner_delta",
                    frame=self.requests - 1,
                    pixels=xs.size,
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
        if time.perf_counter() > limit:
            return reject("timeout")
        if not video_support(history, started, reply, ref, xy, rule):
            return reject("video_change_or_gap")
        if not np.array_equal(history[-1][1], current):
            return reject("stream_device_mismatch")
        return self._finish_recovery(state, pts=history[-1][0] - video.origin)

    def check_terminal_video(self, expected):
        video = self.video
        with video.cv:
            video.check()
            change = max(video.last_change, video.visible_change or 0)
            matches = video.same_pixels(video.latest[1], expected.pixels)
            if change <= video.origin + self.selected["verified"] and matches:
                return
        self.log(
            "terminal_drift",
            verified=self.selected["verified"],
            last_change=change - video.origin,
            matches=matches,
        )
        raise RuntimeError("Display changed during terminal verification")

    def stable_score(self, expected, size):
        """Bracket native grading with fresh observations of the reported state."""
        from .sampling import _validate, same_windows

        scores = []
        for i in range(2):
            if i:
                time.sleep(0.45)
            score = self.evaluate()
            read_at = time.perf_counter() - self.video.origin
            live = self.refresh()
            _validate(live, size)
            # Preserve the raw read even if the display drifted. Only a later
            # evaluation can bind the verified pair to a reward.
            self.log(
                "native_read",
                index=i,
                score=score,
                tree=self.last_tree,
                read_at=read_at,
            )
            self.check_terminal_video(expected)
            if (
                not same_windows(expected, live)
                or not self._editor_matches(live)
                or expected.ui_elements != live.ui_elements
                or not self.video.same_pixels(expected.pixels, live.pixels)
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
        start = self.dispatch if before is not None else time.perf_counter()
        baseline = thumbnail(before.pixels) if before is not None else None
        target = tap(action, size) if before is not None else None
        toggle = (
            before is not None
            and action.type == "click"
            and self.records
            and self.records[-1].get("owner", {}).get("checkable")
        )
        rule = Rule(guard=self.selection.action_guard, quiet=self.selection.quiet)
        # Only post-action observation may wait longer. Never extend a reply lease.
        budget, quiet = self.selection.observation_limits(before is not None)
        deadline = time.perf_counter() + budget
        window_sample = None
        window_since = None
        bound_at = 0.0
        while time.perf_counter() < deadline:
            # Only change the model representation between decisions. Binding a
            # different field restarts the same quiet interval for the new view.
            if self.structured_editor:
                candidate = self.interaction.EditorView.read(self.refresh())
                with video.cv:
                    if candidate != video.editor:
                        video.editor = candidate
                        video.editor_change = video.latest[0]
                        bound_at = time.perf_counter()
            with video.cv:
                video.check()
                ts, rgb, thumb = video.latest
                responded = baseline is None or changed(baseline, thumb)
                ready = self.selection.ready_at(start, video.last_change, responded)
                now = time.perf_counter()
                # A fading scrollbar or late spinner can survive the thumbnail
                # heuristic. Wait before inference, never rewrite the input.
                if video.visible_change is not None:
                    stable_at = max(video.visible_change, bound_at) + quiet
                    if window_since is not None:
                        stable_at = max(
                            stable_at, window_since + self.selection.window_guard
                        )
                    if now < stable_at:
                        video.cv.wait(min(stable_at - now, deadline - now))
                        continue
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
            if (
                not self._editor_matches(state)
                or not video.same_pixels(rgb, state.pixels)
                or (policy.ready is not None and not policy.ready(state))
            ):
                time.sleep(0.08)
                continue
            if (
                before is not None
                and policy.effect is None
                and action.type != "wait"
                and before.ui_elements == state.ui_elements
                and same_context(before, state)
            ):
                time.sleep(0.16)
                continue
            # A switch can start an asynchronous refresh in the same window.
            # Apply the existing settling guard before showing the next frame.
            if before is not None and (toggle or not same_windows(before, state)):
                if window_sample is None or not same_context(window_sample, state):
                    window_sample = state
                    window_since = time.perf_counter()
                    continue
            else:
                window_sample = window_since = None
            first_tree = self.last_tree
            first_state = (
                replace(state, pixels=state.pixels.copy())
                if before is not None
                else None
            )
            effect = self._probe(policy, action, before, state)
            if before is not None and policy.effect is not None and effect is None:
                time.sleep(0.16)
                continue
            changed_effect = effect is not None and effect.verdict == "changed"
            if changed_effect and (
                ts <= self.dispatch or np.array_equal(before.pixels, rgb)
            ):
                # A frame held from before actuation is not evidence of change.
                time.sleep(0.12)
                continue
            # Only a confirmed first effect within budget may finish its
            # second read late. Never start another candidate in grace time.
            if time.perf_counter() > deadline:
                break
            pair_deadline = deadline + (3 if changed_effect else 0)
            # Accessibility may still describe the departing activity.
            time.sleep(0.16)
            latest = self.refresh()
            _validate(latest, size)
            if (
                not self._editor_matches(latest)
                or not same_controls(state, latest, policy.ready)
                or not video.same_pixels(rgb, latest.pixels)
            ):
                continue
            if (
                self._probe(policy, action, before, latest) != effect
                or time.perf_counter() > pair_deadline
            ):
                continue
            with video.cv:
                video.check()
                last_pixels = video.visible_change
                if video.last_change > ts or (
                    last_pixels is not None and last_pixels > ts
                ):
                    continue
                if not video.same_pixels(video.latest[1], rgb):
                    continue
                if target and any(
                    rule.significant(delta(images[-1], img, point(target), rule))
                    for stamp, img in video.history
                    if stamp > ts
                ):
                    continue
                verified = time.perf_counter()
            if video.editor is not None:
                # The projection also governs post-action and terminal selections.
                self.exclusions.add("structured_editor")
            self._state = replace(latest, pixels=rgb)
            self.selected = {
                "pts": ts - video.origin,
                "tree": self.last_tree,
                "first_tree": first_tree,
                "held": ts < start,
                "verified": verified - video.origin,
            }
            if first_state is not None and self.records:
                self._record_post(first_state, latest, effect)
            self.log(
                "selected",
                **self.selected,
                quiet_required=quiet,
                window_seconds=None
                if window_since is None
                else verified - window_since,
                quiet_seconds=None if last_pixels is None else verified - last_pixels,
            )
            return self._state
        raise RuntimeError(
            "No stable frame confirmed within the search and bounded second read"
        )

    def _record_post(self, first, latest, effect):
        record = self.records[-1]
        record["post"] = dict(
            self.selected,
            first_image=self.snapshot(first, "first-post")["image"],
            image=self.snapshot(latest, "post")["image"],
        )
        if effect:
            record["effect"] = {"verdict": effect.verdict, "evidence": effect.evidence}
        self._pending = False
