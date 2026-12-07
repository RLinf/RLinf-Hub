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

"""Check how the Retail agent reports session and cleanup failures."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from omegaconf import OmegaConf
from tau2_retail.agent_loop import RetailAgentLoopWorker
from tau2_retail.chat import LlamaRetailChat


def _worker(*replies):
    return SimpleNamespace(
        cfg=OmegaConf.create(
            {
                "runner": {"seq_length": 10},
                "algorithm": {"sampling_params": {"max_new_tokens": 3}},
            }
        ),
        _chat=LlamaRetailChat(object()),
        _request=AsyncMock(side_effect=replies),
    )


@pytest.mark.parametrize("error_type", [TimeoutError, asyncio.CancelledError])
def test_session_end_error_preserves_the_primary_error(error_type, caplog):
    primary_error = error_type("customer request interrupted")
    cleanup_error = RuntimeError("tool shutdown failed")
    worker = _worker(primary_error, cleanup_error)

    with pytest.raises(error_type) as error:
        asyncio.run(RetailAgentLoopWorker.run_one_query(worker, [], "{}"))

    assert error.value is primary_error
    start, end = worker._request.await_args_list
    assert start.args[1] == "session_start"
    assert end.args == (start.args[0], "session_end")
    cleanup_warnings = [
        record
        for record in caplog.records
        if record.name == "tau2_retail.agent_loop"
        and record.levelno == logging.WARNING
        and record.exc_info is not None
    ]
    assert len(cleanup_warnings) == 1
    assert cleanup_warnings[0].exc_info[1] is cleanup_error


def test_session_end_error_propagates_after_successful_rollout():
    cleanup_error = RuntimeError("tool shutdown failed")
    worker = _worker(
        {
            "done": True,
            "tools": [],
            "messages": [],
            "system_prompt": "policy",
            "reward": 1.0,
            "termination_reason": "user_stop",
        },
        cleanup_error,
    )

    with pytest.raises(RuntimeError) as error:
        asyncio.run(RetailAgentLoopWorker.run_one_query(worker, [], "{}"))

    assert error.value is cleanup_error
