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
#
# Ascend device overlay for the LingBot-VA VA_Server. Authored by Huawei
# Technologies Co., Ltd. (vLLM-Omni LingBot-VA port, Apache-2.0) and kept
# here unchanged apart from this header.

# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep frozen inference weights resident with FSDP."""

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


def retain_inference_weights(
    model, param_dtype=torch.bfloat16, reduce_dtype=torch.float32
):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Retaining weights is restricted to frozen inference")
    policy = MixedPrecisionPolicy(
        param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=False
    )
    # Retain block weights across diffusion steps. Block-level wrapping also
    # avoids redundant attention/FFN FSDP hooks without a model-sized gather.
    options = {"mp_policy": policy, "reshard_after_forward": False}
    for block in model.blocks:
        fully_shard(block, **options)
    fully_shard(model, **options)
    return model


def install(server_module):
    server_module.shard_model = retain_inference_weights
