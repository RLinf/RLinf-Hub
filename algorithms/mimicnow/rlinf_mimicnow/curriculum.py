# Copyright 2027 The RLinf Authors.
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

"""Time-dependent G1 curriculum adapted from MimicNow (Apache-2.0)."""

import math
import time

import torch
from mimicnow import networks
from mimicnow.wm_screen import screen_clips


def learning_rate(args, iteration, elapsed, t1):
    progress = min(1.0, iteration / args.lr_decay_iters)
    base = args.lr * (0.515 + 0.485 * math.cos(math.pi * progress))
    if t1 is None:
        return base * args.lr_boost
    end = args.state_boost_end * t1
    phase = min(1.0, max(0.0, (elapsed - t1) / max(1e-6, end - t1)))
    boost = 1 + (args.lr_boost - 1) * 0.5 * (1 + math.cos(math.pi * phase))
    return base * boost * min(1.0, end / max(elapsed, 1e-6))


class Curriculum:
    def __init__(self, args, sampler, learner, state, platform):
        self.platform = platform
        self.args = args
        self.sampler = sampler
        self.learner = learner
        self.state = state
        self.recent = []
        self.next_exam = 0.0
        self.next_screen = 0.0
        self.duration = 30.0

    @torch.no_grad()
    def advance(self, iteration, elapsed, remaining):
        a, fs, state = self.args, self.sampler, self.state
        if iteration % 50 == 0 and state["t1"] is None:
            count = int((fs.clip_mass > 1e-3).sum())
            state["peak"] = max(count, state["peak"])
            if (
                elapsed > 60
                and count < state["peak"] * a.screen_evidence_half
                and state["t0"] is None
            ):
                state["t0"] = elapsed
            if (
                elapsed > 60 and count < state["peak"] * a.state_half
            ) or remaining <= 0.2 * a.max_wall_seconds:
                state["t1"] = elapsed
        if iteration % 10:
            return
        exam = state["t1"] is not None and elapsed >= a.certify_at_t1 * state["t1"]
        if exam:
            if elapsed < self.next_exam or remaining < max(20, self.duration + 12):
                return
        elif state["t0"] is None or elapsed < self.next_screen:
            return
        start = time.monotonic()
        agent = self.learner
        motion = agent.motion
        peak = torch.zeros(motion.num_bins, device=motion.clip_start.device)
        frame = torch.zeros(
            len(motion.clip_start), dtype=torch.long, device=motion.clip_start.device
        )
        body = torch.zeros_like(frame, dtype=torch.float32)
        extra = {}
        policy = agent.pi
        if exam:
            import copy

            policy = copy.deepcopy(agent.pi).requires_grad_(False)
            policy.exact = True
            extra["body_peak"] = body
        risk, _ = screen_clips(
            motion,
            agent.mdp,
            policy,
            agent.wm,
            a.goal_frames,
            a.hist,
            segment=a.certify_screen_segment,
            runup=a.certify_screen_runup,
            bin_peak=peak,
            peak_frame=frame,
            amp_dtype=networks.AMP_DTYPE,
            **extra,
        )
        fs.observe_screen(peak)
        self.platform.empty_cache()
        if exam:
            failed = risk + body / agent.mdp.cfg.term_height > a.certify_wm_exam
            flag = torch.zeros_like(peak, dtype=torch.bool)
            flag[motion.frame_bin[frame[failed]]] = True
            twins = fs._with_twins(flag)
            self.recent.append(twins)
            self.recent = self.recent[-a.review_recent :]
            fs.ucb_flag = torch.stack(self.recent).any(0)
            fs._burst_join(twins)
            fs.exam_pass((~failed)[motion.bin_clip])
            state["exams"] += 1
            self.duration = time.monotonic() - start
            self.next_exam = elapsed + self.duration + a.screen_evidence_every_s
            print(
                "Exam", state["exams"], "at-risk clips", int(failed.sum()), flush=True
            )
        else:
            self.next_screen = (
                elapsed + (time.monotonic() - start) + a.screen_evidence_every_s
            )
