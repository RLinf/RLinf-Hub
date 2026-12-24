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

"""Run a full demo in one CPU worker without per-step transport."""

from pathlib import Path

from rlinf.scheduler import Worker

from .stack import Trace, load_demo, replay


class StackWorker(Worker):
    """Replay a fixed Stack_D0 demo on the worker's local filesystem."""

    def run_demo(self, dataset: str) -> Trace:
        """Return all simulated states, rewards and flags to the driver."""
        return replay(load_demo(Path(dataset)))
