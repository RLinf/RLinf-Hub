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
"""Rollout and checkpoint lifecycle shared by the driver and Worker."""

import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch

from .device import CPU, require_device
from .learning import Learner, Replay, Settings, finite


def _rlinf_revision() -> str | None:
    """Return the installed RLinf git HEAD for an editable checkout, else None."""
    import rlinf

    repo_root = Path(rlinf.__file__).resolve().parents[1]
    if not (repo_root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except OSError:
        return None
    head = proc.stdout.strip()
    return head if proc.returncode == 0 and head else None


def _runtime(task: str, device: torch.device, legacy: bool = False) -> dict:
    from rlinf.envs.sim.mujoco_warp import mujoco_warp_env

    asset = Path(mujoco_warp_env.__file__).parent / "assets" / f"{task}.xml"
    signature = (
        {}
        if legacy
        else {
            "backend": device.type,
            "core": _rlinf_revision(),
            "generator": device.type,
        }
    )
    if device.type == "cuda":
        props = torch.get_device_module(device).get_device_properties(device)
        signature.update(
            cuda=torch.version.cuda,
            uuid=str(props.uuid),
            capability=(props.major, props.minor),
        )
    return {
        **signature,
        "xml": sha256(asset.read_bytes()).hexdigest(),
        "versions": {
            key: version(key)
            for key in ("rlinf", "torch", "numpy", "mujoco", "mujoco-warp", "warp-lang")
        },
    }


def _diff_mapping(expected: dict, actual: Any) -> tuple[list[str], dict, Any]:
    if not isinstance(actual, dict):
        return ["<type>"], expected, actual
    keys = sorted(
        k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k)
    )
    return (
        keys,
        {k: expected.get(k) for k in keys},
        {k: actual.get(k) for k in keys},
    )


def _validate_checkpoint(
    state: dict,
    c: Settings,
    device: torch.device,
    *,
    check_runtime: bool,
) -> None:
    ckpt_version = state.get("version")
    if ckpt_version not in (1, 2):
        raise ValueError(
            f"Incompatible checkpoint: expected version in (1, 2), got {ckpt_version!r}"
        )
    if ckpt_version == 1 and device.type != "cpu":
        raise ValueError(
            "Incompatible checkpoint: version 1 supports backend='cpu' only, "
            f"got backend={device.type!r}"
        )
    ckpt_backend = state.get("backend", "cpu")
    if ckpt_backend != device.type:
        raise ValueError(
            f"Incompatible checkpoint: expected backend={device.type!r}, "
            f"got {ckpt_backend!r}"
        )
    expected_training = asdict(c)
    if state.get("training") != expected_training:
        keys, exp_sub, got_sub = _diff_mapping(expected_training, state.get("training"))
        raise ValueError(
            f"Incompatible checkpoint: training mismatch on {keys} "
            f"(expected {exp_sub!r}, got {got_sub!r})"
        )
    if check_runtime:
        expected_runtime = _runtime(c.task, device, ckpt_version == 1)
        if state.get("runtime") != expected_runtime:
            keys, exp_sub, got_sub = _diff_mapping(
                expected_runtime, state.get("runtime")
            )
            raise ValueError(
                f"Incompatible checkpoint: runtime mismatch on {keys} "
                f"(expected {exp_sub!r}, got {got_sub!r})"
            )


@contextmanager
def managed_env(env: Any, *, keep_on_success: bool = False):
    """Close the host renderer even if training or synchronization fails."""
    try:
        yield
    except BaseException as error:
        try:
            env.close()
        except BaseException as cleanup:
            if not hasattr(error, "add_note"):
                raise error from cleanup
            error.add_note(f"Environment close also failed: {cleanup!r}")
        raise
    else:
        if not keep_on_success:
            env.close()


class Session:
    """Own one vector environment and its replay and learner."""

    def __init__(self, c: Settings, env: Any, device: torch.device = CPU):
        self.device = device
        self.c, self.env = c, env
        low, high = (
            torch.tensor(x, dtype=torch.float32, device=device)
            for x in (env.action_space.low, env.action_space.high)
        )
        self.agent = Learner(c, env.obs_dim, low, high)
        self.replay = Replay(c, env.obs_dim, len(low), device)
        self.steps = self.discarded = 0
        initial = env.reset()[0]["states"]
        self.obs = initial.clone()
        self._groups = self._optimizer_settings()
        self._check()
        if self.obs.device != device:
            raise ValueError(
                f"Expected reset states on device {device}, got {self.obs.device}"
            )
        expected_shape = (c.worlds, env.obs_dim)
        if self.obs.shape != expected_shape:
            raise ValueError(
                f"Expected reset states shape {expected_shape}, got {tuple(self.obs.shape)}"
            )
        if self.obs.dtype != torch.float32:
            raise ValueError(
                f"Expected reset states dtype torch.float32, got {self.obs.dtype}"
            )
        if not self.obs.isfinite().all():
            raise ValueError(
                "Expected finite float32 reset states, got nonfinite values"
            )

    def _optimizer_settings(self):
        groups = []
        for name, optimizer, module in (
            ("policy", self.agent.policy, self.agent.actor),
            ("critic", self.agent.critic, self.agent.q),
        ):
            (group,) = optimizer.param_groups
            if list(map(id, group["params"])) != list(map(id, module.parameters())):
                raise ValueError(
                    f"Expected {name} optimizer parameters to match module parameter order"
                )
            groups.append({k: v for k, v in group.items() if k != "params"})
        return groups

    def _check(self):
        actual_groups = self._optimizer_settings()
        if actual_groups != self._groups:
            raise ValueError(
                f"Expected optimizer settings {self._groups!r}, got {actual_groups!r}"
            )
        if self.c != self.agent.c:
            raise ValueError(
                f"Expected agent settings {self.c!r}, got {self.agent.c!r}"
            )
        if self.c != self.replay.c:
            raise ValueError(
                f"Expected replay settings {self.c!r}, got {self.replay.c!r}"
            )
        for attr, expected in (
            ("task_name", self.c.task),
            ("seed", self.c.seed),
            ("num_envs", self.c.worlds),
            ("max_episode_steps", self.c.horizon),
            ("auto_reset", True),
            ("ignore_terminations", False),
            ("reward_scale", 1),
            ("use_rel_reward", False),
        ):
            actual = getattr(self.env, attr)
            if actual != expected:
                raise ValueError(f"Expected env.{attr}={expected!r}, got {actual!r}")

    def step(self) -> dict:
        """Take exactly one chunk substep, keeping policy and bootstrap states separate."""
        require_device(self.device, self.c.n)
        self._check()
        with torch.no_grad():
            a = self.agent.action(self.obs, self.c.exploration)
        finite(a)
        obs, r, d, h, info = self.env.chunk_step(a[:, None])
        next_obs = obs[-1]["states"].clone()
        y = next_obs
        done = (d | h)[:, 0]
        if "final_observation" in info[-1]:
            mask = info[-1]["_final_observation"].to(self.device)
            torch._assert_async((mask == done).all(), "Invalid reset mask")
            y = torch.where(
                done[:, None], info[-1]["final_observation"]["states"], next_obs
            )
        else:
            torch._assert_async((~done).all(), "Missing final observation")
        if next_obs.shape != self.obs.shape:
            raise ValueError(
                f"Expected next_obs shape {tuple(self.obs.shape)}, "
                f"got {tuple(next_obs.shape)}"
            )
        for name, tensor in (
            ("reward", r),
            ("bootstrap_obs", y),
            ("next_obs", next_obs),
            ("terminated", d),
            ("truncated", h),
        ):
            if tensor.device != self.device:
                raise ValueError(
                    f"Expected {name} on device {self.device}, got {tensor.device}"
                )
        for x in (r, y, next_obs):
            finite(x)
        self.replay.add(self.obs, a, r[:, 0], y, d[:, 0], h[:, 0])
        self.obs = next_obs
        self.steps += 1
        batch = self.replay.sample(self.agent.rng)
        stats = self.agent.update(batch) if batch is not None else {}
        return dict(reward=r.sum() if r.is_cuda else r.sum().item(), **stats)

    def _parts(self):
        a = self.agent
        return a.actor, a.q, a.target, a.policy, a.critic

    def state(self) -> dict:
        """Return learner state including uncompleted returns for exact test restores."""
        self._check()
        b = self.replay
        return {
            "version": 2,
            "backend": self.device.type,
            "training": asdict(self.c),
            "steps": self.steps,
            "discarded": self.discarded,
            "updates": self.agent.updates,
            "parts": [x.state_dict() for x in self._parts()],
            "rng": self.agent.rng.get_state(),
            "data": b.data,
            "count": b.count,
            "pending": b.pending,
        }

    def restore(self, state: dict, *, fresh_world: bool) -> None:
        """Load into a newly created session, cutting unfinished returns on reset."""
        _validate_checkpoint(state, self.c, self.device, check_runtime=False)
        for obj, data in zip(self._parts(), state["parts"], strict=True):
            obj.load_state_dict(data)
        self._check()
        self.steps, self.discarded = state["steps"], state["discarded"]
        self.agent.updates = state["updates"]
        self.agent.rng.set_state(state["rng"])
        self.replay.data = [x.to(self.device) for x in state["data"]]
        self.replay.count = state["count"].to(self.device)
        if self.c.n == 1:
            if state["pending"]:
                raise ValueError(
                    "Expected empty pending transitions for training.n=1, "
                    f"got {len(state['pending'])} entries"
                )
            if not (state["count"] == self.steps).all():
                raise ValueError(
                    f"Expected replay count == steps ({self.steps}) for training.n=1, "
                    f"got {state['count'].tolist()}"
                )
            self.replay.writes = self.steps
        for opt_name, opt in (
            ("policy", self.agent.policy),
            ("critic", self.agent.critic),
        ):
            for moments in opt.state.values():
                if moments["step"].device.type != "cpu":
                    raise ValueError(
                        f"Expected {opt_name} Adam step tensor on cpu, "
                        f"got {moments['step'].device}"
                    )
                for key in ("exp_avg", "exp_avg_sq"):
                    if moments[key].device != self.device:
                        raise ValueError(
                            f"Expected {opt_name} Adam {key} tensor on {self.device}, "
                            f"got {moments[key].device}"
                        )
        if fresh_world:
            self.discarded += sum(int(row[-1].sum()) for row in state["pending"])
        else:
            self.replay.pending = state["pending"]

    def save(self, path: Path) -> None:
        """Atomically replace a local checkpoint including the next reset RNG."""
        require_device(self.device, self.c.n)
        state = self.state()
        state["runtime"] = _runtime(self.c.task, self.device)
        state["reset_rng"] = self.env._np_generator.bit_generator.state
        if self.device.type == "cuda":
            torch.get_device_module(self.device).synchronize(self.device)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                torch.save(state, f)
                f.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)


def start(
    c: Settings,
    resume: str | None = None,
    *,
    device: torch.device = CPU,
) -> Session:
    """Validate the recipe before allocating a fresh MuJoCo Warp world."""
    from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv

    require_device(device, c.n)
    state = None
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        _validate_checkpoint(state, c, device, check_runtime=True)
    env = MujocoWarpEnv(
        {
            "task_name": c.task,
            "device": str(device),
            "seed": c.seed,
            "max_episode_steps": c.horizon,
        },
        num_envs=c.worlds,
    )
    with managed_env(env, keep_on_success=True):
        if state is not None:
            env._np_generator.bit_generator.state = state["reset_rng"]
        if env.world.device != device:
            raise RuntimeError(
                f"Expected Warp world on device {device}, got {env.world.device}"
            )
        session = Session(c, env, device)
        if state is not None:
            session.restore(state, fresh_world=True)
        return session
