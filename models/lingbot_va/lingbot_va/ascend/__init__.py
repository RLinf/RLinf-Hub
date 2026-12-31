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

"""Ascend device overlays for the upstream LingBot-VA inference server.

The modules in this package are applied only when the worker runs with
``device_profile: ascend``. They keep the frozen diffusion weights resident
on the NPU, cache immutable transformer inputs, and route RoPE through the
NPU fusion operator. The overlays never change model weights or diffusion
math. ``server_reference.py`` is the AST reference used to validate the
upstream server methods before they are rewritten.
"""
