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

"""RLinf extension entry point for the LingBot-VA world action model.

This module stays free of RLinf imports so the native worker process, which
runs without RLinf installed, can import the Ascend overlays from the same
package.
"""

from __future__ import annotations

from typing import Any

__all__ = ["LingbotVAActionModel", "build_lingbotva", "register"]


def register() -> None:
    """Register LingBot-VA through both RLinf hooks in each process."""
    from rlinf.config import SupportedModel
    from rlinf.models import register_model

    from .adapter import build_lingbotva

    try:
        SupportedModel.get("lingbotva")
        return
    except NotImplementedError:
        pass
    register_model("lingbotva", build_lingbotva, category="embodied")
    # register_model also updates the enum; keep the explicit hub hook idempotent.
    SupportedModel.register("lingbotva", force=True)


def __getattr__(name: str) -> Any:
    if name in ("LingbotVAActionModel", "build_lingbotva"):
        from . import adapter

        return getattr(adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
