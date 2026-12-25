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

"""Drive a persistent Stack_D0 simulator through RLinf worker calls."""

from pathlib import Path

import numpy as np
from rlinf.scheduler import Worker

from .stack import StackEpisode, StepResult, load_demo


class StackWorker(Worker):
    """Host one Panda simulator in the worker process."""

    def __init__(self) -> None:
        super().__init__()
        self._episode = StackEpisode()

    def reset(self, dataset: str) -> np.ndarray:
        """Restore the source episode from the local dataset."""
        return self._episode.reset(load_demo(Path(dataset)))

    def step(self, action: np.ndarray) -> StepResult:
        """Apply a driver-supplied action and return state, reward and flags."""
        return self._episode.step(action)

    def close(self) -> None:
        """Release the simulator before shutting down Ray."""
        self._episode.close()
