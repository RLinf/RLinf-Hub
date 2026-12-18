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

"""Register the human-hand VITRA policy in RLinf."""

from rlinf.config import SupportedModel
from rlinf.models import register_model

from .adapter import build_vitra

__all__ = ["build_vitra", "register"]


def register() -> None:
    """Register VITRA once per RLinf process."""
    try:
        SupportedModel.get("vitra")
    except NotImplementedError:
        register_model("vitra", build_vitra, category="embodied")
        SupportedModel.register("vitra", force=True)
