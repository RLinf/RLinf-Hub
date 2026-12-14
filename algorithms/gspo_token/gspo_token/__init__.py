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

from functools import cache


@cache
def register() -> None:
    """Register the GSPO-token reasoning loss once in the current RLinf process."""
    from rlinf.algorithms.registry import register_policy_loss
    from rlinf.utils.utils import sequence_masked_mean

    from .loss import compute_gspo_token_loss

    @register_policy_loss("gspo_token")
    def gspo_token_loss(*, algorithm_cfg, loss_agg_func, **kwargs):
        if algorithm_cfg.get("loss_agg_func") != "seq-mean-token-mean":
            raise ValueError(
                "GSPO-token requires algorithm.loss_agg_func='seq-mean-token-mean'"
            )
        return compute_gspo_token_loss(
            **kwargs, sequence_mean=sequence_masked_mean, loss_agg_func=loss_agg_func
        )
