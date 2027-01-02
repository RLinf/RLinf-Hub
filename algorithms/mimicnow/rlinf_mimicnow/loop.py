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

"""Single-worker optimization using the pinned MimicNow library.

Adapted from wangyenjen/MimicNow (Apache-2.0). The Hub owns scheduling,
loss dispatch, learner state, metrics and export.
"""

import contextlib
import json
from pathlib import Path

import torch
import yaml
from isaaclab.app import add_launcher_args, launch_simulation
from mimicnow import fp8, networks, start_state
from mimicnow.actor_critic import ActorCriticLearner
from mimicnow.actor_optimizer import set_optimizer_lr
from mimicnow.adaptive_actor_replay import AdaptiveActorReplay, load_taxonomy
from mimicnow.body_positions import BodyPositions
from mimicnow.buffer import FIELDS, ReplayBuffer
from mimicnow.collection import compile_collection
from mimicnow.collector import Collector
from mimicnow.compact_motion import CompactMotionLib
from mimicnow.config import parse_args
from mimicnow.env import make_sim
from mimicnow.failure_segment_reset import reference_rarity
from mimicnow.kinematics import G1Kinematics
from mimicnow.local_search import LocalSearch
from mimicnow.mdp import CRITIC_EXTRA, INV_DIM, MDP, OBS_DIM, RewardCfg
from mimicnow.policy_average import PolicyAverage
from mimicnow.replay_archive import ReplayArchive
from mimicnow.robot import default_joint_pos_list
from mimicnow.runtime import RunClock, atomic_json, save_evaluation
from mimicnow.small_matmul import enable
from mimicnow.training_reset import training_sim_class
from mimicnow.world_learner import WorldModelLearner
from scripts.train import yaml_to_argv

from .checkpoint import restore, save
from .curriculum import Curriculum, learning_rate
from .objective import RegisteredActor


class Replay:
    def __init__(self, a):
        self.training_envs = a.num_envs
        self.buffer = ReplayBuffer(a.buffer_steps, a.num_envs, "cuda:0")
        self.buffer.archive = ReplayArchive(
            FIELDS,
            a.num_envs,
            a.replay_archive_levels,
            a.replay_archive_chunks,
            a.replay_archive_chunk_steps,
            "cuda:0",
        )
        self.buffer.archive_mix = a.replay_archive_mix

    def add(self, transition):
        self.buffer.add({k: transition[k][: self.training_envs] for k in FIELDS})


def collection(a, agent, world, env, clock, platform):
    motion = agent.motion
    fs = env.failure_sampler
    fs.enable_review(
        a.failure_review_share, mode="levels", levels=a.failure_review_levels
    )
    _, labels = reference_rarity(motion, return_labels=True)
    labels = labels.to(device="cuda", dtype=torch.long)
    sizes = torch.bincount(labels)
    used = sizes > 0
    env.base_cluster = ((sizes.cumsum(0) - sizes)[used], sizes[used], labels.argsort())
    platform.empty_cache()
    replay = Replay(a)
    sampler = AdaptiveActorReplay(
        replay.buffer,
        motion,
        load_taxonomy(a.adaptive_actor_taxonomy, motion),
        a.horizon,
        a.adaptive_actor_share,
    )
    agent.adaptive_sampler = sampler
    agent.start_hooks.append(sampler.record_accepted)
    collector = Collector(
        env,
        agent.pi,
        agent.mdp,
        compile_collection(env.mdp, a.goal_frames),
        replay,
        world,
        a,
        clock,
    )
    fs.set_mirror_pooling(motion.names)
    collector.observers.append(fs.observe)
    collector.search = LocalSearch(
        env,
        a.num_envs - a.validation_envs,
        a.search_groups,
        a.search_variants,
        a.search_horizon,
        a.search_push,
        a.search_sigma,
        a.search_opening_share,
        hazard_source=lambda: getattr(fs, "last_hazard", None),
    )
    collector.search.start_round(collector.obs_hist)
    collector.learner_observers.append(sampler.observe_after_add)
    return collector, replay.buffer


def train(cfg, started, platform):
    from torch._inductor import config

    config.max_autotune = config.max_autotune_gemm = False
    config.triton.autotune_pointwise = False
    config.coordinate_descent_tuning = False
    native = yaml.safe_load(Path("configs/mimicnow.yaml").read_text())
    native.update(
        iterations=cfg.iterations,
        seed=cfg.seed,
        log_dir=cfg.output,
        max_wall_seconds=cfg.max_wall_seconds,
    )
    a = parse_args(yaml_to_argv(native), extend=add_launcher_args)
    clock = RunClock(started, a.max_wall_seconds)
    atomic_json(Path(cfg.output) / "args.json", vars(a))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    networks.AMP_DTYPE = {"bf16": torch.bfloat16, "fp32": None}[a.amp_dtype]
    enable()
    dev = "cuda:0"
    kin = G1Kinematics(dev)
    motion = CompactMotionLib.from_dir(a.motion_dir, kin, dev)
    mdp = MDP(
        kin,
        motion,
        torch.tensor(default_joint_pos_list(), device=dev),
        cfg=RewardCfg(term_height=a.train_term_height, term_tilt=a.train_term_tilt),
    )
    wm = networks.WorldModel(
        hidden=tuple(a.wm_hidden), semi_implicit=a.wm_semi_implicit
    ).to(dev)
    if a.fp8:
        fp8.compile_quantization()
        fp8.convert(wm)
    goals = 73 * a.goal_frames
    pi = networks.Policy(
        OBS_DIM,
        goals,
        hist=a.hist,
        hidden=tuple(a.policy_hidden),
        action_prior=a.action_prior,
        action_prior_rho=a.action_prior_rho,
    ).to(dev)
    pi.set_symmetric(True)
    if a.fp8:
        fp8.convert(pi)
    critic = networks.TwinCritic(
        INV_DIM + CRITIC_EXTRA + goals, a.critic_smoothness
    ).to(dev)
    for model in (wm, pi, critic):
        for norm in model.modules():
            if isinstance(norm, networks.RunningNorm):
                norm.update = torch.compile(norm.update_resident, fullgraph=True)
    ema = PolicyAverage(pi, 0.5 ** (1 / a.handin_ema_halflife), a.handin_ema_start_s)
    world = WorldModelLearner(wm, a, clock, dev)
    world.body_positions = BodyPositions(kin)
    agent = ActorCriticLearner(pi, wm, critic, mdp, motion, a, clock, ema, dev)
    agent.actor_graph = RegisteredActor.from_graph(agent.actor_graph)
    sim = make_sim(dev)
    tracking = training_sim_class(training_envs=a.num_envs - a.validation_envs)
    with launch_simulation(sim, a):
        env = tracking(
            sim,
            a.num_envs,
            motion,
            MDP(kin, motion, mdp.default_q, cfg=mdp.cfg),
            gamma=a.gamma,
            max_episode_steps=a.max_episode_steps,
        )
        if a.start_gap:
            start_state.install(env, kin, a.start_gap)
        return optimize(cfg, a, clock, agent, world, env, platform)


def optimize(cfg, a, clock, agent, world, env, platform):
    from collections import defaultdict

    out = Path(cfg.output)
    ema = agent.policy_average
    models = {
        "actor": agent.pi,
        "critic": agent.critic,
        "target": agent.target_critic,
        "world": agent.wm,
        "average": ema.module,
        "actor_opt": agent.opt_pi,
        "critic_opt": agent.opt_v,
        "world_opt": world.opt,
    }
    start, steps, elapsed = 0, 0, 0.0
    state = {"peak": 0, "t0": None, "t1": None, "exams": 0}
    if cfg.resume:
        start, steps, state, elapsed = restore(cfg, models, agent)
    collector, buffer = collection(a, agent, world, env, clock, platform)
    collector.sim_steps = steps
    fs = env.failure_sampler
    curriculum = Curriculum(a, fs, agent, state, platform)
    stats = defaultdict(list)
    collector.collect(max(a.warmup_steps, a.wm_window), stats)
    fs.refresh_hazard()
    stream = None
    completed = start
    with (out / "metrics.jsonl").open("w") as log:
        for i in range(start, a.iterations):
            if not clock.can_update():
                break
            now = elapsed + clock.elapsed()
            curriculum.advance(i, now, clock.limit - clock.elapsed())
            lr = learning_rate(a, i, now, state["t1"])
            for opt, rate in (
                (world.opt, lr),
                (agent.opt_v, lr * a.critic_lr_multiplier),
                (agent.opt_pi, lr * a.policy_lr / a.lr),
            ):
                set_optimizer_lr(opt, rate)
            if i >= max(start, a.wm_only_iters) + 50 and stream is None:
                stream = platform.Stream()
                collector.enable_overlap()
                ready = [platform.Event(), platform.Event()]
                for event in ready:
                    event.record()
            slot = i % 2
            if stream is not None:
                platform.current_stream().wait_event(ready[slot])
                collector.load(slot)
            collector.collect(
                int((i + 1) / a.utd) - int(i / a.utd),
                stats,
                deferred=stream is not None,
            )
            if stream is not None:
                stream.wait_stream(platform.current_stream())
            with (
                platform.stream(stream)
                if stream is not None
                else contextlib.nullcontext()
            ):
                if stream is not None:
                    collector.apply_staged(stream)
                batches = (
                    a.wm_batches_after_warmup
                    if i >= a.wm_batch_switch_iter
                    else a.wm_batches
                )
                for _ in range(batches):
                    wm_loss, _ = world.update(buffer)
                losses = {"world": wm_loss}
                if i >= a.wm_only_iters:
                    actor, value, reward, norm, survival = agent.update(
                        buffer, elapsed + clock.elapsed()
                    )
                    losses.update(
                        actor=actor,
                        critic=value,
                        reward=reward,
                        grad_norm=norm,
                        survival=survival,
                    )
                if stream is not None:
                    collector.snapshot(slot)
                    ready[slot].record()
            completed = i + 1
            if (
                completed % a.log_every == 0
                or completed == a.iterations
                or completed == cfg.save_at
            ):
                platform.synchronize()
                row = dict(
                    iteration=completed,
                    seconds=clock.elapsed(),
                    steps=collector.sim_steps,
                    lr=lr,
                    **{k: float(v) for k, v in losses.items()},
                )
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(row, flush=True)
                fs.refresh_hazard()
                stats.clear()
            if completed == cfg.save_at:
                save(
                    out / "intermediate.pt",
                    models,
                    agent,
                    completed,
                    collector.sim_steps,
                    state,
                    a.seed,
                    elapsed + clock.elapsed(),
                )
    platform.synchronize()
    save(
        out / "learner.pt",
        models,
        agent,
        completed,
        collector.sim_steps,
        state,
        a.seed,
        elapsed + clock.elapsed(),
    )
    timing = save_evaluation(
        out / "final.pt",
        ema.inference_policy(agent.pi),
        a,
        clock,
        completed,
        collector.sim_steps,
        policy_source="ema",
    )
    atomic_json(out / "timing.json", {**timing, **state})
    if completed != a.iterations:
        raise RuntimeError("Training deadline reached. Resume with learner.pt")
    return {
        "start_iteration": start,
        "actor_steps": agent.opt_pi.steps,
        "exams": state["exams"],
    }
