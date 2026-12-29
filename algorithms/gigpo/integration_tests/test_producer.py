# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Producer lifecycle tests through the real registered dispatcher."""

import pytest
import torch
from gigpo.math import ContractError
from gigpo.runtime import register
from gigpo.runtime.adapter import compute_gigpo_advantages
from gigpo.runtime.producer import MetadataProducer, export_core_batch
from rlinf.algorithms.registry import calculate_adv_and_returns
from rlinf.algorithms.utils import build_dynamic_advantage_kwargs


class Navigation:
    """Engineering environment; owns transition rewards and terminal events."""

    def __init__(self):
        self.x = 0
        self.remaining = 4
        self.done = False

    @property
    def state(self):
        return (self.x, self.remaining)

    def step(self, action):
        assert not self.done
        self.x += action
        self.remaining -= 1
        code = (
            1
            if self.x == 2
            else 2
            if self.x == -1
            else 3
            if self.remaining == 0
            else None
        )
        self.done = code is not None
        return self.state, 1.0 if self.x == 2 else -0.125, code


def make_group(prefix, unequal=False):
    p = MetadataProducer(prefix, (prefix + "-a", prefix + "-b"))
    for name, actions in (
        (prefix + "-a", [1, 1]),
        (prefix + "-b", [1, -1, -1] if unequal else [0, -1]),
    ):
        env = Navigation()
        p.begin_episode(name, env.state)
        for i, action in enumerate(actions):
            prompt = (10,) * ([2, 2, 3][i % 3])
            response = (20,) * (1 + i % 2)
            p.observe_action(name, i, env.state, str(action), prompt, response)
            state, reward, code = env.step(action)
            p.record_transition(name, i, reward, state)
            if code is not None:
                p.end_episode(name, code)
                p.finalize_reward(name, float(code == 1))
        assert env.done
    p.finalize()
    return p


def run(ps, keep=None, order=None):
    b, ids = export_core_batch(ps, keep, order)
    register()
    cfg = {
        "adv_type": "gigpo",
        "group_size": 2,
        "gamma": 1.0,
        "gigpo_mode": "mean_norm",
        "step_advantage_w": 0.5,
        "gigpo_manifest_version": 1,
        "normalize_advantages": False,
    }
    return (
        calculate_adv_and_returns(
            **build_dynamic_advantage_kwargs(b, cfg, task_type="reasoning")
        ),
        b,
        ids,
    )


def test_lifecycle_unequal_dispatch_and_snapshot():
    ps = [make_group("g0", True), make_group("g1", False)]
    before = [p.snapshot() for p in ps]
    (out, ret), b, _ids = run(ps)
    assert ret is None and len(out) == 9
    assert [p.snapshot() for p in ps] == before
    assert b["extra:gigpo_manifest"].shape == (9, 4, 3)
    assert b["extra:turn_index"].dtype == torch.int64


def test_reorder_and_cross_group_anchor_isolation():
    ps = [make_group("g0"), make_group("g1")]
    _, _, ids = run(ps)
    order = list(reversed(ids))
    (out, _), _, _ = run(ps, order=order)
    assert len(out) == 8


@pytest.mark.parametrize(
    "kind",
    [
        "missing_episode",
        "duplicate_turn",
        "missing_reward",
        "truncated",
        "late_action",
        "double_reward",
    ],
)
def test_lifecycle_rejects_invalid_events(kind):
    p = MetadataProducer("x", ("a", "b"))
    p.begin_episode("a", (0, 1))
    if kind == "late_action":
        with pytest.raises(ContractError):
            p.observe_action("a", 1, (0, 1), "x", (1,), (2,))
        return
    p.observe_action("a", 0, (0, 1), "x", (1,), (2,))
    if kind == "missing_reward":
        with pytest.raises(ContractError):
            p.end_episode("a", 1)
        return
    p.record_transition("a", 0, 0.0, (0, 0))
    if kind == "double_reward":
        with pytest.raises(ContractError):
            p.record_transition("a", 0, 0.0, (0, 0))
            return
    p.end_episode("a", 3 if kind == "truncated" else 1)
    p.finalize_reward("a", 0.0)
    if kind == "duplicate_turn":
        with pytest.raises(ContractError):
            p.observe_action("a", 1, (0, 0), "x", (1,), (2,))
    elif kind == "missing_episode" or kind == "truncated":
        with pytest.raises(ContractError):
            p.finalize()


@pytest.mark.parametrize("unequal", [False, True])
def test_producer_math_oracle_and_alignment(unequal):
    from gigpo.math import GiGPOConfig, compute_gigpo
    from tests.differential_support import independent_result_for_batch
    from tests.fixtures import make_batch

    ps = [make_group("g0", unequal), make_group("g1", unequal)]
    (actual, ret), _b, _ids = run(ps)
    specs = []
    for g in range(2):
        eps = []
        # Independently specified transition rewards and states; no producer output used.
        for ep, rewards, anchors in [
            (0, [-0.125, 1.0], [0, 2]),
            (1, [-0.125] * (3 if unequal else 2), [0, 2, 1] if unequal else [0, 1]),
        ]:
            masks = [
                [False] * [2, 2, 3][i % 3] + [True] * (1 + i % 2)
                for i in range(len(rewards))
            ]
            eps.append(
                {
                    "episode_id": 2 * g + ep,
                    "outcome": float(ep == 0),
                    "rewards": rewards,
                    "anchors": anchors,
                    "masks": masks,
                }
            )
        specs.append({"group_id": g, "episodes": eps})
    expected = make_batch(specs)
    cfg = GiGPOConfig(step_advantage_weight=0.5)
    oracle = independent_result_for_batch(expected, cfg)
    math = compute_gigpo(expected, cfg)
    for got, want, independent in zip(actual, math.advantages, oracle.advantages):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            got, torch.tensor(independent, dtype=torch.float32), rtol=1e-5, atol=1e-6
        )
    if not unequal:
        for got, value in zip(actual, [0.78125, 0.5, -0.78125, -0.5] * 2):
            assert got[-1].item() == value
    assert ret is None


@pytest.mark.parametrize("drop", [1, 2, 4, 8])
def test_filtering_keeps_independent_manifest_and_fails(drop):
    ps = [make_group("g0"), make_group("g1")]
    _, _b, ids = run(ps)
    keep = list(ids)[drop:]
    filtered, _retained = export_core_batch(ps, keep_rows=keep)
    assert filtered["extra:gigpo_manifest"].shape[1:] == (4, 3)
    assert [len(ep.turns) for p in ps for ep in p.snapshot()] == [2] * 4
    cfg = {
        "adv_type": "gigpo",
        "group_size": 2,
        "gamma": 1.0,
        "gigpo_mode": "mean_norm",
        "step_advantage_w": 0.5,
        "gigpo_manifest_version": 1,
    }
    with pytest.raises(ContractError):
        compute_gigpo_advantages(
            **build_dynamic_advantage_kwargs(filtered, cfg, task_type="reasoning")
        )


def test_rebasing_identity_and_permutation_equivalence():
    ps = [make_group("right"), make_group("left")]
    (original, _), b, ids = run(ps)
    assert b["idx_to_traj"] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert ids[0] == ("right", "right-a", 0) and ids[4] == ("left", "left-a", 0)
    (changed, _), _, changed_ids = run(ps, order=list(reversed(ids)))
    for row, identity in zip(changed, changed_ids):
        torch.testing.assert_close(row, original[ids.index(identity)])
    # Equal canonical states share anchors; future-budget-distinct states do not.
    a = b["extra:anchor_state_id"]
    assert a[0] == a[2] and a[0] != a[3] and a[0] == a[4]


@pytest.mark.parametrize(
    "event",
    [
        "gap",
        "duplicate_action",
        "duplicate_transition",
        "state",
        "premature_outcome",
        "extra_episode",
        "duplicate_begin",
        "double_end",
        "double_outcome",
        "double_finalize",
        "after_finalize",
        "invalid_state",
        "nan_reward",
        "missing_transition",
        "bad_order",
        "duplicate_group",
    ],
)
def test_atomic_invalid_lifecycle_events(event):
    p = MetadataProducer("g", ("a", "b"))
    p.begin_episode("a", (0, 4))
    before = p.snapshot()
    if event == "gap":
        f = lambda: p.observe_action("a", 1, (0, 4), "1", (1,), (2,))
    elif event == "premature_outcome":
        f = lambda: p.finalize_reward("a", 1.0)
    elif event == "extra_episode":
        f = lambda: p.begin_episode("c", (0, 4))
    elif event == "duplicate_begin":
        f = lambda: p.begin_episode("a", (0, 4))
    elif event == "invalid_state":
        f = lambda: p.observe_action("a", 0, [0, 4], "1", (1,), (2,))
    else:
        p.observe_action("a", 0, (0, 4), "1", (1,), (2,))
        before = p.snapshot()
        if event == "duplicate_action":
            f = lambda: p.observe_action("a", 0, (0, 4), "1", (1,), (2,))
        elif event == "nan_reward":
            f = lambda: p.record_transition("a", 0, float("nan"), (1, 3))
        elif event == "missing_transition":
            f = lambda: p.observe_action("a", 1, (1, 3), "1", (1,), (2,))
        else:
            p.record_transition("a", 0, -0.125, (1, 3))
            before = p.snapshot()
            if event == "duplicate_transition":
                f = lambda: p.record_transition("a", 0, -0.125, (1, 3))
            elif event == "state":
                f = lambda: p.observe_action("a", 1, (9, 3), "1", (1,), (2,))
            else:
                p = make_group("g")
                before = p.snapshot()
                if event == "double_end":
                    f = lambda: p.end_episode("g-a", 1)
                elif event == "double_outcome":
                    f = lambda: p.finalize_reward("g-a", 1.0)
                elif event == "double_finalize":
                    f = p.finalize
                elif event == "after_finalize":
                    f = lambda: p.begin_episode("g-a", (0, 4))
                elif event == "bad_order":
                    f = lambda: export_core_batch([p], row_order=[])
                else:
                    f = lambda: export_core_batch([p, p])
    with pytest.raises(ContractError):
        f()
    assert p.snapshot() == before


@pytest.mark.parametrize("code", [3, 4])
def test_explicit_unsupported_closure(code):
    p = MetadataProducer("g", ("a", "b"))
    for ep in ("a", "b"):
        p.begin_episode(ep, (0, 1))
        p.observe_action(ep, 0, (0, 1), "wait", (1,), (2,))
        p.record_transition(ep, 0, -0.125, (0, 0))
        p.end_episode(ep, code)
        p.finalize_reward(ep, 0.0)
    with pytest.raises(ContractError, match="truncated/interrupted"):
        p.finalize()
    with pytest.raises(ContractError):
        export_core_batch([p])
