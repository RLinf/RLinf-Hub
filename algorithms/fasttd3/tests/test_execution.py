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
"""Exercise the production driver with simulated device failures."""

import sys
from types import SimpleNamespace as NS

import pytest
import rlinf_fasttd3.device as binding
import rlinf_fasttd3.train as driver
import torch
from omegaconf import OmegaConf
from rlinf_fasttd3.session import managed_env


@pytest.fixture
def simulated(monkeypatch):
    events = []
    uid = "GPU-00000000-0000-0000-0000-000000000001"
    gpu = NS(uuid=uid, pci_bus_id="test")
    stream = NS(device=torch.device("cuda", 0), cuda_stream=17)
    shared = NS(device=gpu, cuda_stream=17)

    def sync():
        events.append("sync")

    stream.synchronize = sync

    class Scope:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            events.append("enter")

        def __exit__(self, *args):
            events.append("exit")

    wp = NS(
        init=lambda: None,
        get_cuda_device_count=lambda: 1,
        get_device=lambda _: gpu,
        get_cuda_device=lambda: gpu,
        get_stream=lambda _: shared,
        stream_from_torch=lambda _: shared,
        ScopedStream=Scope,
    )
    platform = NS(
        is_available=lambda: True,
        device_count=lambda: 1,
        current_device=lambda: 0,
        current_stream=lambda _: stream,
        get_device_properties=lambda _: gpu,
    )
    for key, value in {
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
        "FASTTD3_EXCLUSIVE": "1",
        "FASTTD3_GPU_UUID": uid,
        "FASTTD3_PCI_BUS_ID": "test",
        "RAY_ACTOR": "0",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(binding, "_failed", False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "warp", wp)
    monkeypatch.setattr(torch.version, "cuda", "simulated")
    monkeypatch.setattr(torch, "get_device_module", lambda _: platform)
    monkeypatch.setattr(driver, "validate", lambda cfg: NS(worlds=4, delay=2))
    return NS(events=events, stream=stream, shared=shared, wp=wp, platform=platform)


@pytest.mark.parametrize(
    "fault",
    [
        "normal",
        "default",
        "binding",
        "start",
        "step",
        "sync",
        "close",
        "save",
        "torch",
        "warp",
        "device",
        "rank",
    ],
)
def test_driver_boundaries(simulated, monkeypatch, tmp_path, fault):
    sim = simulated
    path = tmp_path / "state"
    path.write_bytes(b"old")
    cfg = OmegaConf.create(
        {"backend": "cuda", "resume": None, "checkpoint": str(path), "steps": 1}
    )

    def fail(event):
        sim.events.append(event)
        raise RuntimeError(event)

    if fault == "default":
        sim.stream.cuda_stream = 0
        sim.shared.cuda_stream = None
    if fault == "binding":
        sim.shared.cuda_stream = 99
    if fault == "sync":
        sim.stream.synchronize = lambda: fail("sync")

    def close():
        if fault in ("start", "step", "close"):
            fail("close")
        sim.events.append("close")

    def step():
        if fault == "step":
            fail("step")
        if fault == "torch":
            sim.stream.cuda_stream = 99
        if fault == "warp":
            sim.shared.cuda_stream = 99
        if fault == "device":
            sim.wp.get_cuda_device = lambda: None
        if fault == "rank":
            sim.platform.current_device = lambda: 1
        sim.events.append("step")
        return {"reward": 0.0}

    def save(dest):
        sim.events.append("save")
        dest.write_bytes(b"new")
        if fault == "save":
            sim.shared.cuda_stream = 99

    def start(*args, **kwargs):
        env = NS(close=close)
        with managed_env(env, keep_on_success=True):
            if fault == "start":
                fail("start")
            return NS(
                env=env, step=step, save=save, steps=1, agent=NS(updates=0), discarded=0
            )

    monkeypatch.setattr(driver, "start", start)
    if fault in ("normal", "default"):
        driver.train(cfg)
        assert sim.events == ["enter", "step", "save", "close", "sync", "exit"]
        assert path.read_bytes() == b"new"
    else:
        reason = fault if fault in ("start", "step", "close", "sync") else "stream"
        with pytest.raises(RuntimeError, match=reason) as caught:
            driver.train(cfg)
        assert path.read_bytes() == b"old"
        assert sim.events.count("close") == int(fault != "binding")
        assert sim.events.count("sync") == int(fault == "sync")
        assert "exit" not in sim.events
        if fault in ("start", "step"):
            assert "close" in str(
                getattr(caught.value, "__notes__", caught.value.__cause__)
            )
        if fault not in ("sync", "save", "close"):
            assert "save" not in sim.events
    assert binding._active.get() == binding.CPU


def test_nested_failure(simulated):
    with pytest.raises(RuntimeError, match="process exit"), binding.execution("cuda"):
        assert simulated.events == ["enter"]
        with pytest.raises(ValueError), binding.execution("cuda"):
            raise ValueError
    assert simulated.events == ["enter"]


@pytest.mark.parametrize(
    "target", ["existing", "late", "link", "dangling", "repeat", "fresh", "disabled"]
)
def test_nested_checkpoint(simulated, monkeypatch, tmp_path, target):
    path = tmp_path / "checkpoint"
    source = tmp_path / "resume"
    if target != "dangling":
        source.write_bytes(b"original")
    if target in ("link", "dangling"):
        path.symlink_to(source)
    if target == "existing":
        path.write_bytes(b"original")

    cfg = OmegaConf.create(
        {
            "backend": "cuda",
            "steps": 1,
            "resume": str(source) if target == "fresh" else None,
            "checkpoint": None if target == "disabled" else str(path),
        }
    )

    def save(dest):
        dest.write_bytes(b"new")
        if target == "late":
            path.write_bytes(b"original")

    def start(settings, resume, *, device):
        assert resume == cfg.resume
        return NS(
            env=NS(close=lambda: None),
            step=lambda: {"reward": 0.0},
            save=save,
            steps=1,
            agent=NS(updates=0),
            discarded=0,
        )

    monkeypatch.setattr(driver, "start", start)
    with binding.execution("cuda"):
        if target in ("fresh", "repeat", "disabled"):
            driver.train(cfg)
            if target != "disabled":
                assert path.read_bytes() == b"new"
        if target not in ("fresh", "disabled"):
            with pytest.raises(FileExistsError):
                driver.train(cfg)
    assert path.is_symlink() == (target in ("link", "dangling"))
    if target == "dangling":
        assert not source.exists()
    else:
        assert source.read_bytes() == b"original"
    if target == "disabled":
        assert not path.exists()
    elif target != "dangling":
        assert path.read_bytes() == (
            b"new" if target in ("repeat", "fresh") else b"original"
        )
    assert not any(p.is_dir() for p in tmp_path.iterdir())
