# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exception-path cleanup contracts for native ALFWorld orchestration."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ray
from gigpo.scripts.native_alfworld import _cleanup_and_write_receipt
from rlinf.scheduler import Worker
from rlinf.scheduler.worker.worker_group import WorkerGroup


def _empty_group():
    return WorkerGroup(Worker, (), {})


def test_all_groups_and_metric_logger_are_cleaned_and_receipted(tmp_path):
    groups = [_empty_group(), _empty_group()]
    calls = []
    for index, group in enumerate(groups):
        original = group._close

        def close(original=original, index=index):
            calls.append(index)
            return original()

        group._close = close
    metric_logger = SimpleNamespace(finish=lambda: calls.append("logger"))
    report, errors = _cleanup_and_write_receipt(
        (("rollout", "actor"), groups),
        SimpleNamespace(metric_logger=metric_logger),
        tmp_path,
        False,
    )
    assert calls == [1, 0, "logger"]
    assert not errors
    assert report["status"] == "PASS"
    assert json.loads((tmp_path / "cleanup_report.json").read_text()) == report


def test_partial_cleanup_failures_do_not_skip_other_resources(tmp_path):
    groups = [_empty_group(), _empty_group()]
    calls = []
    groups[0]._close = lambda: (_ for _ in ()).throw(RuntimeError("rollout close"))
    original_close = groups[1]._close
    groups[1]._close = lambda: (calls.append("actor"), original_close())[-1]
    logger_error = OSError("logger finish")
    metric_logger = SimpleNamespace(finish=lambda: (_ for _ in ()).throw(logger_error))
    report, errors = _cleanup_and_write_receipt(
        (("rollout", "actor"), groups),
        SimpleNamespace(metric_logger=metric_logger),
        tmp_path,
        False,
    )
    assert calls == ["actor"]
    assert len(errors) == 2
    assert report["status"] == "FAIL"
    assert report["metric_logger"] == "FAIL"
    assert (
        json.loads((tmp_path / "cleanup_report.json").read_text())["status"] == "FAIL"
    )


def test_receipt_write_failure_does_not_mask_training_exception(tmp_path):
    group = _empty_group()
    original = RuntimeError("training failure")
    with patch.object(Path, "write_text", side_effect=OSError("disk unavailable")):
        try:
            try:
                raise original
            finally:
                report, errors = _cleanup_and_write_receipt(
                    (("actor",), [group]), None, tmp_path, True
                )
        except RuntimeError as caught:
            assert caught is original
        else:
            raise AssertionError("original training exception was not propagated")
    assert not errors
    assert report["receipt_write_error"]["exception_type"] == "OSError"
    assert report["training_exception_in_flight"] is True


def test_receipt_write_failure_is_cleanup_failure_without_training_exception(tmp_path):
    group = _empty_group()
    with patch.object(Path, "write_text", side_effect=OSError("disk unavailable")):
        report, errors = _cleanup_and_write_receipt(
            (("actor",), [group]), None, tmp_path, False
        )
    assert len(errors) == 1 and isinstance(errors[0], OSError)
    assert report["receipt_write_error"]["exception_type"] == "OSError"


def test_group_close_failure_requests_kill_for_each_worker(tmp_path):
    group = _empty_group()
    actor_handles = [object(), object()]
    group._workers = [SimpleNamespace(worker=actor) for actor in actor_handles]
    group._close = lambda: (_ for _ in ()).throw(RuntimeError("worker close failed"))
    killed = []
    with patch.object(
        ray, "kill", side_effect=lambda actor, no_restart: killed.append(actor)
    ):
        report, errors = _cleanup_and_write_receipt(
            (("actor",), [group]), None, tmp_path, False
        )
    assert killed == actor_handles
    assert isinstance(errors[0], RuntimeError)
    assert report["worker_groups"][0]["fallback_kill_attempts"] == [
        {"rank": 0, "status": "KILL_REQUESTED"},
        {"rank": 1, "status": "KILL_REQUESTED"},
    ]


def test_cleanup_helper_is_idempotent(tmp_path):
    group = _empty_group()
    close = group._close
    close_calls = []
    group._close = lambda: (close_calls.append("close"), close())[-1]
    logger_calls = []
    runner = SimpleNamespace(
        metric_logger=SimpleNamespace(finish=lambda: logger_calls.append("finish"))
    )
    _cleanup_and_write_receipt((("actor",), [group]), runner, tmp_path, False)
    second, errors = _cleanup_and_write_receipt(
        (("actor",), [group]), runner, tmp_path, False
    )
    assert not errors
    assert close_calls == ["close"]
    assert logger_calls == ["finish"]
    assert second["worker_groups"][0]["status"] == "ALREADY_CLOSED"
    assert second["metric_logger"] == "ALREADY_FINISHED"


def test_online_native_group_close_is_repeatable():
    from gigpo.scripts.online_alfworld import close_worker_groups

    group = _empty_group()
    assert close_worker_groups((("actor", group),)) == []
    assert close_worker_groups((("actor", group),)) == []
    assert group.worker_info_list == []
    assert group._cluster is None


def test_online_cleanup_one_failure_does_not_skip_other_group():
    from gigpo.scripts.online_alfworld import close_worker_groups

    rollout = _empty_group()
    actor = _empty_group()
    with (
        patch.object(rollout, "_close", side_effect=RuntimeError("cleanup failed")),
        patch.object(actor, "_close", wraps=actor._close) as close_actor,
    ):
        errors = close_worker_groups(
            (("rollout", rollout), ("actor", actor), ("absent", None))
        )
    close_actor.assert_called_once_with()
    assert errors == [
        {
            "worker_group": "rollout",
            "exception_type": "RuntimeError",
            "message": "cleanup failed",
        }
    ]
