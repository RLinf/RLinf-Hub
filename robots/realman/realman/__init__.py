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

"""RLinf extension for the six-axis RealMan RM65."""


def register() -> None:
    """Register the arm, robot and Gymnasium task in the current process."""
    from .robot import register_robot
    from .task import register_reach

    register_robot()
    register_reach()


def __getattr__(name: str):
    """Keep the public arm import lazy until the driver is requested."""
    if name == "RM65Arm":
        from .robot import RM65Arm

        return RM65Arm
    raise AttributeError(name)
