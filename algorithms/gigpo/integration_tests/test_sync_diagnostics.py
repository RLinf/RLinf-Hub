# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Focused contracts for opt-in sync diagnostics."""

import json
import threading
from types import SimpleNamespace

import pytest
from gigpo.runtime.sync_diagnostics import (
    _display_identity,
    emit_sync_event,
    install_collective_observers,
    summarize_tensors,
)
from gigpo.runtime.worker import native_rollout_sync_destination


def test_event_is_json_and_correlated_by_worker_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("GIGPO_SYNC_RUN_ID", "test-run")
    monkeypatch.setenv("GIGPO_SYNC_LOG_DIR", str(tmp_path))
    emit_sync_event("actor", "actor_send_call", bucket_index=0)
    files = list(tmp_path.glob("actor-pid*.jsonl"))
    assert len(files) == 1
    event = json.loads(files[0].read_text().strip())
    assert event["run_id"] == "test-run"
    assert event["role"] == "actor"
    assert event["stage"] == "actor_send_call"
    assert event["bucket_index"] == 0
    assert event["pid"] > 0 and event["host"]


def test_concurrent_events_append_complete_json_lines(tmp_path, monkeypatch):
    monkeypatch.setenv("GIGPO_SYNC_LOG_DIR", str(tmp_path))
    threads = [
        threading.Thread(
            target=emit_sync_event,
            args=("rollout", "recv_begin"),
            kwargs={"index": index},
        )
        for index in range(20)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    lines = next(tmp_path.glob("rollout-pid*.jsonl")).read_text().splitlines()
    assert len(lines) == 20
    assert {json.loads(line)["index"] for line in lines} == set(range(20))


def test_logging_and_file_failures_never_escape(tmp_path, monkeypatch):
    monkeypatch.setenv("GIGPO_SYNC_LOG_DIR", str(tmp_path / "file"))
    monkeypatch.setattr(
        "gigpo.runtime.sync_diagnostics._LOGGER.info",
        lambda *args: (_ for _ in ()).throw(OSError("logger down")),
    )
    monkeypatch.setattr(
        "gigpo.runtime.sync_diagnostics.Path.mkdir",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk down")),
    )
    emit_sync_event("actor", "actor_send_error", error="original")


def test_tensor_summary_excludes_values():
    torch = pytest.importorskip("torch")
    info = summarize_tensors({"weight": torch.ones(2, 3), "name": "not a tensor"})
    assert info == {
        "tensor_count": 1,
        "numel": 6,
        "bytes": 24,
        "bytes_exact": True,
        "dtypes": ["torch.float32"],
        "shapes": [[2, 3]],
    }


def test_tensor_summary_reads_cuda_ipc_descriptor_without_rebuilding():
    def rebuild_cuda_tensor(*_args):
        raise AssertionError("descriptor must not rebuild or read tensor data")

    info = summarize_tensors(
        {
            "weight": (
                rebuild_cuda_tensor,
                (None, (2, 3), None, None, None, "torch.float16"),
            )
        }
    )
    assert info["tensor_count"] == 1
    assert info["numel"] == 6
    assert info["bytes"] == 12
    assert info["dtypes"] == ["torch.float16"]


def test_rollout_recv_preserves_original_exception(tmp_path, monkeypatch):
    import threading as threading_module

    from gigpo.runtime.rollout_worker import GiGPOAlfworldRolloutWorker

    monkeypatch.setenv("GIGPO_SYNC_LOG_DIR", str(tmp_path))
    failure = TimeoutError("original recv timeout")
    worker = object.__new__(GiGPOAlfworldRolloutWorker)
    worker.cfg = SimpleNamespace(actor=SimpleNamespace(group_name="ActorGroup"))
    worker._policy_lock = threading_module.RLock()
    worker._policy_model = SimpleNamespace(state_dict=lambda: {"weight": object()})
    worker._pending_policy_version = 0
    worker._policy_ready = True
    worker._ensure_policy = lambda: None
    worker.recv = lambda *_args, **_kwargs: (_ for _ in ()).throw(failure)
    with pytest.raises(TimeoutError) as captured:
        GiGPOAlfworldRolloutWorker.sync_model_from_actor(worker)
    assert captured.value is failure
    event_files = list(tmp_path.glob("rollout-pid*.jsonl"))
    assert event_files
    events = [json.loads(line) for line in event_files[0].read_text().splitlines()]
    assert [
        event["stage"] for event in events if event["stage"].startswith("recv_")
    ] == [
        "recv_begin",
        "recv_error",
    ]
    assert events[-1]["traceback"].find("original recv timeout") >= 0


def test_collective_observer_records_manager_return_and_group_members(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GIGPO_SYNC_LOG_DIR", str(tmp_path))

    class Group:
        _group_name = "cg-ActorGroup-0-RolloutGroup-0"
        _worker_addresses = ("ActorGroup:0", "RolloutGroup:0")

        def _init_group(self):
            self._rank = 1
            self._group_info = SimpleNamespace(
                world_size=2,
                workers=[
                    SimpleNamespace(address="ActorGroup:0"),
                    SimpleNamespace(address="RolloutGroup:0"),
                ],
            )

    class ManagerProxy:
        def get_collective_group(self, name):
            assert name == Group._group_name

        def register_collective_group(self, _group):
            pass

        def get_master_port_info(self, _name):
            return None

        def set_master_port_info(self, _name, _port):
            return None

        def get_worker_info(self, _address):
            return None

    class Worker:
        worker_address = "RolloutGroup:0"
        _collective = SimpleNamespace(
            _coll_manager=ManagerProxy(), _worker_manager=ManagerProxy()
        )

        def _setup_managers(self):
            return None

        def _get_collective_group(self, peer):
            self._collective._coll_manager.get_collective_group(Group._group_name)
            return Group()

    worker = Worker()
    install_collective_observers(worker, "actor")
    group = worker._get_collective_group("ActorGroup:0")
    group._init_group()
    events = [
        json.loads(line)
        for path in tmp_path.glob("actor-pid*.jsonl")
        for line in path.read_text().splitlines()
    ]
    stages = [event["stage"] for event in events]
    assert "manager_get_group_begin" in stages
    assert "manager_get_group_return" in stages
    assert "collective_group_init_return" in stages
    complete = next(
        event for event in events if event["stage"] == "collective_group_init_return"
    )
    assert complete["world_size"] == 2
    assert len(complete["members"]) == 2


def test_native_hf_rollout_address_is_root_worker_rank():
    assert native_rollout_sync_destination(0, 1, 1, 1) == 0
    with pytest.raises(NotImplementedError, match="requires Actor rank 0/world size 1"):
        native_rollout_sync_destination(0, 2, 1, 1)
    with pytest.raises(NotImplementedError, match="one root Rollout worker process"):
        native_rollout_sync_destination(0, 1, 1, 2)


def test_worker_address_logging_uses_canonical_name():
    class Address:
        def get_name(self):
            return "GiGPORollout:0"

    assert _display_identity(Address()) == "GiGPORollout:0"
    assert _display_identity((Address(), 0)) == ["GiGPORollout:0", 0]


def test_collective_observer_and_emit_are_noops_without_sync_log_dir(monkeypatch):
    monkeypatch.delenv("GIGPO_SYNC_LOG_DIR", raising=False)
    logged = []
    monkeypatch.setattr(
        "gigpo.runtime.sync_diagnostics._LOGGER.info",
        lambda *args: logged.append(args),
    )

    class Worker:
        def _get_collective_group(self, peer):
            return peer

    worker = Worker()
    original = worker._get_collective_group
    install_collective_observers(worker, "rollout")
    assert worker._get_collective_group == original
    assert not getattr(worker._get_collective_group, "_gigpo_observed", False)
    emit_sync_event("rollout", "recv_begin", group="ActorGroup")
    assert logged == []
