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

"""InSync EB-ALFRED reward scored by an InSync environment pool.

Each sample's answer is a state index of InSync's RL buffer. The pool executes the
response as a plan from that state and returns ``R = S - lambda * V``: task success
minus lambda times the inconsistencies its world-state verifier flags.
"""

import math
import numbers
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import requests
from omegaconf import DictConfig


def _is_number(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _state_index(answer) -> int:
    # RLinf's VLM dataset passes each answer as str(answer).
    if isinstance(answer, str) and answer.isascii() and answer.isdigit():
        return int(answer)
    if (
        isinstance(answer, numbers.Integral)
        and not isinstance(answer, bool)
        and answer >= 0
    ):
        return int(answer)
    raise ValueError(f"Expected a buffer state index >= 0 as answer, got {answer!r}")


class InsyncReward:
    def __init__(self, config: DictConfig):
        pool_url = config.get("pool_url", "http://localhost:18765")
        if not isinstance(pool_url, str) or not pool_url.rstrip("/"):
            raise ValueError(
                f"Expected reward.pool_url to be the pool's URL, got {pool_url!r}"
            )
        self.pool_url = pool_url.rstrip("/")
        self.max_workers = int(config.get("max_workers", 64))
        self.retries = int(config.get("retries", 8))
        self.timeout = float(config.get("timeout", 1800))
        if self.max_workers < 1:
            raise ValueError(
                f"Expected reward.max_workers >= 1, got {self.max_workers}"
            )
        if self.retries < 1:
            raise ValueError(f"Expected reward.retries >= 1, got {self.retries}")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError(f"Expected reward.timeout > 0 seconds, got {self.timeout}")

    def _score(self, state_idx: int, response: str) -> float:
        # 0 is a legitimate reward (failed task, no violations), so an unscored
        # sample must fail the step rather than enter the group advantage as 0.
        last_error = None
        for attempt in range(self.retries):
            if attempt:
                time.sleep(min(60, 10 * attempt))
            try:
                resp = requests.post(
                    f"{self.pool_url}/score",
                    json={"state_idx": state_idx, "response": response},
                    timeout=self.timeout,
                )
                out = resp.json()
                # The pool answers a request it cannot serve with {"error": ...},
                # with HTTP 200 or 503.
                if isinstance(out, dict) and "error" in out:
                    last_error = out["error"]
                    continue
                if not 200 <= resp.status_code < 300:
                    raise ValueError(f"HTTP {resp.status_code} from /score: {out!r}")
                if not isinstance(out, dict) or not _is_number(out.get("reward")):
                    raise ValueError(
                        f"expected {{'reward': <number>}} from /score, got {out!r}"
                    )
                reward = float(out["reward"])
                if not math.isfinite(reward):
                    raise ValueError(f"expected a finite reward, got {reward}")
                return reward
            except (requests.RequestException, ValueError, OverflowError) as e:
                last_error = e
        raise RuntimeError(
            f"InSync pool {self.pool_url} did not score state {state_idx} "
            f"after {self.retries} attempts: {last_error}"
        )

    def get_reward(
        self, completions: list[str], answers: list, **kwargs
    ) -> list[float]:
        if isinstance(answers, (str, bytes)) or not isinstance(answers, Sequence):
            raise TypeError(
                f"Expected a list of buffer state indices as answers, got {answers!r}"
            )
        if len(answers) != len(completions):
            raise ValueError(
                f"Expected {len(completions)} answers (one buffer state index per "
                f"completion), got {len(answers)}"
            )
        states = [_state_index(a) for a in answers]
        workers = min(self.max_workers, max(1, len(completions)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(self._score, states, completions))
