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
"""Exercise CUDA device resolution, stream scoping, and atomic save boundaries."""

import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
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
    stream = NS(device=torch.device("cuda", 0), cuda_stream=17)
    shared = NS(cuda_stream=17)

    def sync():
        events.append("sync")

    stream.synchronize = sync

    class Scope:
        def __init__(self, target_stream):
            self.stream = target_stream

        def __enter__(self):
            events.append("enter")

        def __exit__(self, *args):
            events.append("exit")

    wp = NS(
        init=lambda: None,
        get_cuda_device_count=lambda: 1,
        stream_from_torch=lambda _: shared,
        ScopedStream=Scope,
    )
    platform = NS(
        is_available=lambda: True,
        device_count=lambda: 1,
        current_device=lambda: 0,
        current_stream=lambda _: stream,
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setitem(sys.modules, "warp", wp)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch, "get_device_module", lambda _: platform)
    monkeypatch.setattr(driver, "validate", lambda cfg: NS(worlds=4, delay=2))
    return NS(events=events, stream=stream, shared=shared, wp=wp, platform=platform)


@pytest.mark.parametrize(
    "fault",
    ["normal", "start", "step", "save", "close", "sync"],
)
def test_driver_boundaries(simulated, monkeypatch, tmp_path, fault):
    sim = simulated
    path = tmp_path / "state.pt"
    path.write_bytes(b"old")
    cfg = OmegaConf.create(
        {"backend": "cuda", "resume": None, "checkpoint": str(path), "steps": 1}
    )

    def fail(event):
        sim.events.append(event)
        raise RuntimeError(event)

    if fault == "sync":
        sim.stream.synchronize = lambda: fail("sync")

    def close():
        if fault in ("start", "step", "close"):
            fail("close")
        sim.events.append("close")

    def step():
        if fault == "step":
            fail("step")
        sim.events.append("step")
        return {"reward": 0.0}

    def save(dest: Path):
        sim.events.append("save")
        with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(b"new")
                if fault == "save":
                    fail("save")
                f.close()
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)

    def start(*args, **kwargs):
        env = NS(close=close)
        with managed_env(env, keep_on_success=True):
            if fault == "start":
                fail("start")
            return NS(
                env=env, step=step, save=save, steps=1, agent=NS(updates=0), discarded=0
            )

    monkeypatch.setattr(driver, "start", start)
    if fault == "normal":
        summary = driver.train(cfg)
        assert summary["transitions"] == 4
        assert sim.events == ["enter", "step", "save", "close", "sync", "exit"]
        assert path.read_bytes() == b"new"
    else:
        with pytest.raises(RuntimeError, match=fault) as caught:
            driver.train(cfg)
        assert sim.events.count("close") == 1
        assert "exit" in sim.events
        if fault in ("start", "step"):
            assert "close" in str(
                getattr(caught.value, "__notes__", caught.value.__cause__)
            )
        if fault in ("start", "step", "save"):
            assert path.read_bytes() == b"old"
        if fault in ("start", "step"):
            assert "save" not in sim.events
    assert list(tmp_path.iterdir()) == [path]
    assert binding._active.get() == binding.CPU


def test_execution_device_validation(simulated, monkeypatch):
    with (
        pytest.raises(ValueError, match="backend.*'mps'"),
        binding.execution("mps"),
    ):
        pytest.fail("Invalid backend should fail")

    with binding.execution("cpu") as cpu_device:
        assert cpu_device == binding.CPU

    with binding.execution("cuda") as cuda_device:
        assert cuda_device == torch.device("cuda", 0)
        with (
            pytest.raises(RuntimeError, match="Nested execution"),
            binding.execution("cuda"),
        ):
            pytest.fail("Nested CUDA scope should fail")

    simulated.platform.device_count = lambda: 2
    with (
        pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES.*got 2"),
        binding.execution("cuda"),
    ):
        pytest.fail("Multiple visible GPUs should fail")

    simulated.platform.device_count = lambda: 1
    simulated.wp.get_cuda_device_count = lambda: 0
    with (
        pytest.raises(RuntimeError, match="Warp.*got 0"),
        binding.execution("cuda"),
    ):
        pytest.fail("Warp device mismatch should fail")

    simulated.platform.is_available = lambda: False
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with (
        pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"),
        binding.execution("cuda"),
    ):
        pytest.fail("Unavailable CUDA should fail")
