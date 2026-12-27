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

"""Extra RoboTwin ``adjust_bottle`` seeds for RLinf's ``seeds_path``."""

from pathlib import Path

__all__ = ["SEEDS_PATH"]

#: 513 accepted ``adjust_bottle`` seeds in 1263-1902, in the format of RLinf's
#: ``rlinf/envs/sim/robotwin/seeds/train_seeds.json``.
SEEDS_PATH = (
    Path(__file__).resolve().parents[1] / "seeds" / "adjust_bottle_extra_seeds.json"
)
