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

"""One RLinf worker owns the simulator and learner lifecycle."""

import os
import sys
import time
from pathlib import Path

from rlinf.scheduler import Worker

from . import load_loss


class MimicNowWorker(Worker):
    def fit(self, cfg):
        started = time.monotonic()
        load_loss()
        root = Path(cfg.source)
        os.chdir(root)
        sys.path.insert(0, str(root))
        for name, subdir in (
            ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
            ("TRITON_CACHE_DIR", "triton"),
            ("CUDA_CACHE_PATH", "cuda"),
            ("WARP_CACHE_PATH", "warp"),
        ):
            os.environ[name] = str(Path(cfg.cache) / subdir)
        import torch

        if (
            self.torch_platform is None
            or self.torch_platform.device_count() != 1
            or torch.version.cuda is None
        ):
            raise RuntimeError("One CUDA device required per worker")
        ptxas = Path(torch.__file__).parent / "bin/ptxas"
        if ptxas.is_file():
            os.environ.setdefault("TRITON_PTXAS_BLACKWELL_PATH", str(ptxas))
        import warp

        warp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
        from mimicnow.compiler_cleanup import shutdown_inductor_workers

        from .loop import train

        try:
            return train(cfg, started, self.torch_platform)
        finally:
            shutdown_inductor_workers()
