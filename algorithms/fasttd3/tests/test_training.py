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
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import rlinf_fasttd3
import rlinf_fasttd3.session as session_mod
import torch
from hydra import compose, initialize_config_dir
from rlinf.utils.ext_module import load_user_extension_module
from rlinf_fasttd3.learning import Replay, Settings, project
from rlinf_fasttd3.session import Session, _rlinf_revision, start


@pytest.fixture
def recipe(monkeypatch):
    monkeypatch.setenv("RLINF_EXT_MODULE", "rlinf_fasttd3")
    load_user_extension_module()
    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
    ):
        return Settings(**compose(config_name="train").training)


def test_registration(recipe):
    from rlinf.algorithms.registry import get_policy_loss

    loss = get_policy_loss("fasttd3")
    rlinf_fasttd3.register()
    assert loss is get_policy_loss("fasttd3")
    with pytest.raises(NotImplementedError):
        loss(logprobs=torch.zeros(1))
    assert loss(twin_q_values=torch.tensor([[1.0, 4.0], [3.0, 2.0]]))[0] == -1.5
    with pytest.raises(ValueError, match="warmup"):
        replace(recipe, warmup=recipe.capacity * recipe.worlds + 1)


def test_int_overrides_for_float_fields(recipe):
    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
    ):
        cfg = compose(
            config_name="train",
            overrides=[
                "training.exploration=0",
                "training.lower=-16",
                "training.upper=48",
                "training.gamma=1",
            ],
        )
    settings = Settings(**cfg.training)
    for field_name, expected in (
        ("exploration", 0.0),
        ("lower", -16.0),
        ("upper", 48.0),
        ("gamma", 1.0),
    ):
        val = getattr(settings, field_name)
        assert type(val) is float and val == expected
    assert asdict(settings)["lower"] == asdict(recipe)["lower"]
    assert asdict(settings)["upper"] == asdict(recipe)["upper"]

    for bad_field, bad_val in (
        ("gamma", True),
        ("exploration", False),
        ("gamma", float("nan")),
        ("upper", float("inf")),
        ("lower", float("-inf")),
        ("worlds", True),
        ("worlds", 4.0),
    ):
        with pytest.raises(ValueError, match=bad_field):
            replace(recipe, **{bad_field: bad_val})


def test_validation_error_messages(recipe):
    cases = [
        ({"task": "cheetah"}, r"task.*'cheetah'"),
        ({"batch": recipe.worlds * recipe.capacity + 1}, r"batch"),
        ({"warmup": recipe.worlds * recipe.capacity + 1}, r"warmup"),
        ({"n": recipe.capacity + 1}, r"\bn\b"),
        ({"atoms": 1}, r"atoms.*1"),
        ({"lower": 10.0, "upper": 10.0}, r"lower.*upper"),
        ({"gamma": 0.0}, r"gamma.*0\.0"),
        ({"tau": 1.5}, r"tau.*1\.5"),
        ({"lr": 0.0}, r"lr.*0\.0"),
        ({"exploration": -0.1}, r"exploration.*-0\.1"),
        ({"smoothing": -0.2}, r"smoothing.*-0\.2"),
        ({"clip": -0.5}, r"clip.*-0\.5"),
    ]
    for kwargs, pattern in cases:
        with pytest.raises(ValueError, match=pattern):
            replace(recipe, **kwargs)


def test_projection():
    z = torch.arange(-1.0, 2.0)
    p = torch.tensor([[[0.5, 0, 0.5]], [[0.0, 1.0, 0.0]]]).expand(2, 5, 3)
    r = torch.tensor([0.0, 2.0, -2.0, 0.5, 0.25])
    result = project(p, z, r, torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0]))
    # Equal means select head two. Clipping makes head one win at +0.5.
    torch.testing.assert_close(
        result,
        torch.tensor(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.25, 0.25, 0.5],
                [0.0, 0.75, 0.25],
            ]
        ),
    )


def test_replay(recipe):
    c = replace(recipe, n=3, capacity=3, gamma=0.5)
    b = Replay(c, 1, 1)
    ids = torch.arange(4)
    for i in range(13):
        s = (ids * 100 + i).float()
        b.add(
            s[:, None],
            -s[:, None],
            10 * s + 1,
            (s + 1)[:, None],
            (ids == 1) & (i == 0),
            (ids == 2) & (i == 1),
        )
        if i == 0:
            assert b.count.tolist() == [0, 1, 0, 0] and b.data[3][0, 1] == 0
        if i == 1:
            assert b.count.tolist() == [0, 1, 2, 0] and b.data[3][0, 2] == 0.25
            assert b.data[4][0, 2] == 202
            assert b.sample(torch.Generator()) is None
        if i == 2:
            assert b.data[2][0, 0] == 11.75 and b.count[0] == 1
        if i >= 4:
            for j in range(4):
                for k in range(i - 4, i - 1):
                    if (j == 1 and k == 0) or (j == 2 and k < 2):
                        continue
                    row = k % 3
                    assert b.data[0][row, j] == 100 * j + k
                    assert b.data[2][row, j] == 17.5 * (100 * j + k) + 11.75
                    assert b.data[3][row, j] == 0.125


class Stream:
    """Deterministic fixture with a full reset of the episode clock."""

    action_space = SimpleNamespace(low=[-1.0], high=[1.0])
    task_name = "hopper"
    num_envs = 4
    obs_dim = 1
    auto_reset = True
    ignore_terminations = use_rel_reward = False
    reward_scale = 1

    def __init__(self, c):
        self.seed = c.seed
        self.max_episode_steps = c.horizon

    def reset(self):
        self.clock = 0
        return {"states": torch.zeros(4, 1)}, {}

    def chunk_step(self, actions):
        self.clock += 1
        term = torch.tensor([True, False, True, False])[:, None]
        timeout = torch.tensor([False, True, True, False])[:, None]
        y = actions[:, 0] + self.clock
        done = term | timeout
        return (
            [{"states": y.masked_fill(done, 0)}],
            y,
            term,
            timeout,
            [{"final_observation": {"states": y}, "_final_observation": done[:, 0]}],
        )


def test_continuation(recipe, tmp_path):
    c = replace(recipe, n=3)
    a = Session(c, Stream(c))
    a.step()
    assert a.replay.data[3][0].tolist() == pytest.approx([0, c.gamma, 0, 0])
    assert a.replay.data[4][0, 1] != a.obs[1]
    for _ in range(4):
        a.step()
    path = tmp_path / "exact.pt"
    torch.save((a.state(), a.obs, a.env.clock), path)
    reused = Stream(c)
    reused.clock = 8
    b = Session(c, reused)
    assert b.env.clock == 0
    state, b.obs, b.env.clock = torch.load(path, weights_only=True)
    assert a.env.clock == b.env.clock
    b.restore(state, fresh_world=False)
    for _ in range(6):
        assert a.step() == b.step()
        left, right = a.state(), b.state()
        assert left.pop("backend") == right.pop("backend")
        assert left.pop("training") == right.pop("training")
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_delayed_update(recipe):
    a = Session(recipe, Stream(recipe))
    agent = a.agent
    before = [p.clone() for p in agent.actor.parameters()]
    a.step()
    assert agent.updates == 0
    target = [p.clone() for p in agent.target.parameters()]
    a.step()
    assert agent.updates == 1 and all(
        torch.equal(p, q) for p, q in zip(before, agent.actor.parameters())
    )
    for old, p, q in zip(target, agent.target.parameters(), agent.q.parameters()):
        torch.testing.assert_close(p, old.lerp(q, recipe.tau))
    a.step()
    assert any(not torch.equal(p, q) for p, q in zip(before, agent.actor.parameters()))
    agent.critic.param_groups[0]["lr"] *= 2
    with pytest.raises(ValueError, match="optimizer settings"):
        a.step()
    assert a.env.clock == 3


def test_restart(recipe, tmp_path):
    path = tmp_path / "run.pt"
    c = replace(recipe, n=3, horizon=20)
    a = start(c)
    try:
        for _ in range(3):
            a.step()
        a.save(path)
        saved = path.read_bytes()
        rng = torch.get_rng_state()
        with pytest.raises(ValueError, match="gamma"):
            start(replace(c, gamma=0.5), path)
        assert torch.equal(rng, torch.get_rng_state()) and path.read_bytes() == saved
        a.env.reward_scale = 2
        with pytest.raises(ValueError, match="reward_scale"):
            a.save(path)
        assert path.read_bytes() == saved
        a.env.reward_scale = 1
        expected = a.env.reset()[0]["states"].clone()
    finally:
        a.env.close()
    b = start(c, path)
    try:
        assert b.discarded == 8 and torch.equal(b.obs, expected)
        for n in (0, 0, 1):
            b.step()
            assert b.agent.updates == n
        assert torch.equal(b.replay.data[0][1], expected)
    finally:
        b.env.close()


@pytest.mark.parametrize("preexisting", [True, False])
def test_save_midwrite_failure(recipe, tmp_path, monkeypatch, preexisting):
    path = tmp_path / "checkpoint.pt"
    run = start(recipe)
    try:
        run.step()
        if preexisting:
            run.save(path)
            original = path.read_bytes()
            assert len(original) > 0
            run.step()
        before_files = set(tmp_path.iterdir())
        real_save = torch.save

        def failing_save(obj, f, *args, **kwargs):
            f.write(b"partial-checkpoint")
            f.flush()
            raise OSError("simulated disk full")

        monkeypatch.setattr(torch, "save", failing_save)
        with pytest.raises(OSError, match="simulated disk full"):
            run.save(path)

        monkeypatch.setattr(torch, "save", real_save)
        assert set(tmp_path.iterdir()) == before_files
        if preexisting:
            assert path.read_bytes() == original
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            assert loaded["steps"] == 1
        else:
            assert not path.exists()
    finally:
        run.env.close()


def test_rlinf_revision_and_commit_drift(recipe, tmp_path, monkeypatch):
    import rlinf

    # Editable checkout resolves a 40-char git HEAD; non-git install falls back to None.
    repo_root = Path(rlinf.__file__).resolve().parents[1]
    rev = _rlinf_revision()
    if (repo_root / ".git").exists():
        assert isinstance(rev, str) and len(rev) == 40
    else:
        assert rev is None

    fake_pkg = tmp_path / "site-packages" / "rlinf" / "__init__.py"
    fake_pkg.parent.mkdir(parents=True)
    fake_pkg.write_text("")
    with monkeypatch.context() as m:
        m.setattr(rlinf, "__file__", str(fake_pkg))
        assert _rlinf_revision() is None

    # Save under commit A, then fail resume when commit drifts to B.
    path = tmp_path / "drift.pt"
    monkeypatch.setattr(session_mod, "_rlinf_revision", lambda: "a" * 40)
    run = start(recipe)
    try:
        run.step()
        run.save(path)
    finally:
        run.env.close()
    monkeypatch.setattr(session_mod, "_rlinf_revision", lambda: "b" * 40)
    with pytest.raises(ValueError, match=r"runtime mismatch.*\['core'\]"):
        start(recipe, path)


def test_target_noise(recipe):
    a = Session(recipe, Stream(recipe)).agent
    x = torch.zeros(4, 1)
    rng = a.rng.clone_state()
    eps = (torch.randn(4, 1, generator=rng) * 10).clamp(-0.2, 0.2)
    assert eps.abs().max() == 0.2
    torch.testing.assert_close(a.action(x, 10, 0.2), (a.actor(x) + eps).clamp(-1, 1))
    torch.testing.assert_close(a.action(x, 10, 0.0), a.actor(x))


@pytest.mark.parametrize(
    "task,axis,height", [("hopper", 1, 0.53), ("humanoid", 2, 0.82)]
)
def test_partial_reset(recipe, task, axis, height):
    run = start(replace(recipe, task=task))
    env = run.env
    try:
        # One termination, one timeout, both, and one continuing world.
        env.world.qpos[[0, 2], axis] = height
        env.world.forward()
        env._elapsed_steps[[1, 2]] = recipe.horizon - 1
        env._last_obs = env.task.observe(env.world).clone()
        run.obs = env._last_obs.clone()
        run.step()
        torch.testing.assert_close(run.obs, env.task.observe(env.world))
        torch.testing.assert_close(
            run.replay.data[3][0], torch.tensor([0.0, recipe.gamma, 0.0, recipe.gamma])
        )
        assert (run.replay.data[4][0] == run.obs).all(1).tolist() == [
            False,
            False,
            False,
            True,
        ]
        run.step()
        assert torch.equal(run.replay.data[0][1, 3], run.replay.data[4][0, 3])
    finally:
        env.close()


def test_policy_boundary(recipe):
    from rlinf.algorithms.registry import get_policy_loss, policy_loss

    v = torch.tensor([[1.0, 3.0, 2.0], [4.0, 2.0, 2.0]], requires_grad=True)
    p = torch.zeros(2, 3, 1, requires_grad=True)
    mask = torch.zeros_like(v, dtype=torch.bool)
    with pytest.raises(NotImplementedError):
        policy_loss(
            loss_type="fasttd3",
            task_type="embodied",
            reward_type="action_level",
            logprob_type="action_level",
            values=v,
            logprobs=p,
            old_logprobs=p.detach(),
            advantages=torch.ones_like(v),
            loss_mask=mask,
        )
    loss = get_policy_loss("fasttd3")
    for extra in ({"values": v}, {"logprobs": p}, {"loss_mask": mask}, {"mask": ~mask}):
        with pytest.raises(NotImplementedError):
            loss(twin_q_values=v, **extra)
    objective, _ = loss(twin_q_values=v)
    objective.backward()
    torch.testing.assert_close(
        v.grad, torch.tensor([[-1 / 3, 0.0, -1 / 6], [0.0, -1 / 3, -1 / 6]])
    )


def test_collision(recipe, monkeypatch):
    from omegaconf import OmegaConf
    from rlinf.algorithms import registry
    from rlinf_fasttd3.learning import Learner
    from rlinf_fasttd3.train import main, train

    monkeypatch.setitem(
        registry.LOSS_REGISTRY, "fasttd3", registry.get_policy_loss("fasttd3")
    )

    @registry.register_policy_loss("fasttd3")
    def other(**kwargs):
        pytest.fail("foreign loss invoked")

    load_user_extension_module()
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/train.yaml")
    del cfg.hydra
    for entry in (
        rlinf_fasttd3.register,
        lambda: main(cfg),
        lambda: train(cfg),
        lambda: Learner(recipe, 1, torch.zeros(1), torch.ones(1)),
    ):
        with pytest.raises(RuntimeError, match="fasttd3"):
            entry()


def test_hydra_boundary(recipe, tmp_path):
    from rlinf_fasttd3.train import main

    dest = tmp_path / "existing.pt"
    dest.write_bytes(b"keep")
    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
    ):
        for override in (
            "+device=cuda",
            "+reward_scale=2.0",
            "+stepz=1",
            "+training.extra=1",
            "~training.n",
            "~steps",
            "steps=0",
            "worker=1",
            "resume=false",
            "training.width=0",
        ):
            cfg = compose(
                config_name="train",
                overrides=[override, f"checkpoint={dest}", "hydra.run.dir=checks"],
            )
            with pytest.raises(ValueError):
                main(cfg)
            assert dest.read_bytes() == b"keep"


def test_flat_replay(recipe):
    c = replace(recipe, capacity=3, warmup=9)
    b = Replay(c, 1, 1)
    rng = torch.Generator().manual_seed(106)
    reference = rng.clone_state()
    for i in range(11):
        s = (torch.arange(4) + 10 * i).float()
        term = torch.tensor([True, False, True, False])
        b.add(
            s[:, None],
            -s[:, None],
            s,
            s[:, None] + 1,
            term,
            torch.tensor([False, True, True, False]),
        )
        s.zero_()
        got = b.sample(rng)
        if i < 2:
            assert got is None
            continue
        ids = torch.randint(12, (c.batch,), generator=reference)
        world = ids // 3
        expected = 10 * (i - (i - ids % 3) % 3) + world
        state, action, reward, discount, successor = got
        assert torch.equal(state.flatten(), expected)
        assert torch.equal(reward, expected)
        assert torch.equal(action.flatten(), -expected)
        assert torch.equal(successor.flatten(), expected + 1)
        assert torch.equal(discount, (world % 2) * c.gamma)


def test_device_contract(recipe):
    from omegaconf import OmegaConf
    from rlinf_fasttd3.device import require_device
    from rlinf_fasttd3.train import validate
    from rlinf_fasttd3.worker import FastTD3Worker

    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/train.yaml")
    del cfg.hydra
    cfg.backend = "cuda"
    with pytest.raises(ValueError, match="worker=false.*True"):
        validate(cfg)
    cfg.worker = False
    cfg.training.n = 3
    with pytest.raises(ValueError, match="training.n=1.*3"):
        validate(cfg)
    with pytest.raises(ValueError, match="training.n == 1.*3"):
        require_device(torch.device("cuda"), 3)
    with pytest.raises(RuntimeError, match="execution device"):
        start(recipe, device=torch.device("cuda"))
    worker = FastTD3Worker.__new__(FastTD3Worker)
    with pytest.raises(ValueError, match="backend='cpu' only.*'cuda'"):
        worker.fit(cfg)


def test_backend_checkpoint(recipe, tmp_path):
    path = tmp_path / "wrong.pt"
    torch.save({"version": 2, "backend": "cuda"}, path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Incompatible checkpoint.*backend"):
        start(recipe, path)
    assert path.read_bytes() == original
