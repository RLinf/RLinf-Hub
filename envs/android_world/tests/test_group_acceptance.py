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

import pytest

from android_world_adapter.group_acceptance import summarize


def test_no_imputation_or_partial_admission():
    rows = [
        {
            "id": i,
            "reward": r,
            "reference_reward": r,
            "attempt": True,
            "requests": int(r is not None),
            "eligible": r is not None,
            "reason": "unknown",
        }
        for i, r in enumerate([0, 1, None, None])
    ]
    summary = summarize(rows, False)
    assert summary["negative"] == summary["reference_kept"] == 1
    assert summary["unknown"] == 2 and summary["negative_admitted"] == 0
    assert summary["query_gap"] == 1
    with pytest.raises(ValueError):
        summarize(rows, True)
    with pytest.raises(ValueError):
        summarize(rows[:2] * 2, False)
    assert summarize(rows[:2], True)["negative_admitted"] == 1
    rows[1]["reward"] = 0
    with pytest.raises(ValueError):
        summarize(rows[:2], True)
