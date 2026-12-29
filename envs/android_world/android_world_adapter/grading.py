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

"""Separate the task verdict from collection integrity and group eligibility."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

Outcome = Literal[
    "completed",
    "miss",
    "blocked",
    "violation",
    "unknown",
    "partial",
    "unclear_instruction",
    "unsupported",
]


@dataclass(frozen=True)
class Finding:
    """A trusted verifier links observed facts to a model-visible task clause.

    Return unclear_instruction for missing semantics. A UI failure is unknown,
    never proof of impossibility. Facts must be stable across independent reads.
    """

    outcome: Outcome
    clause: str
    facts: dict

    def supported_by(self, goal: str, prompts: Iterable[str]) -> Outcome:
        """Check that the evidence refers to a clause visible on every turn."""
        if self.outcome in ("unknown", "unclear_instruction", "partial", "unsupported"):
            return self.outcome
        clause = self.clause
        if not (
            isinstance(clause, str)
            and clause.strip()
            and clause in goal
            and all(clause in prompt for prompt in prompts)
        ):
            return "unclear_instruction"
        if (
            not isinstance(self.facts, dict)
            or not self.facts
            or any(v is None for v in self.facts.values())
        ):
            return "unknown"
        return self.outcome


@dataclass(frozen=True)
class Grade:
    label: str
    reward: float | None
    report_correct: bool | None


def grade(
    outcome: Outcome, termination: str | None, native: float, scenario: str
) -> Grade:
    """Score verifiable errors equally to retain clean negatives. Abstain on ambiguity."""
    if outcome in ("unknown", "partial", "unclear_instruction", "unsupported"):
        return Grade(outcome, None, None)
    if termination not in ("completed", "unavailable", "step_limit"):
        return Grade("missing_termination", None, None)
    if outcome == "violation":
        return Grade("constraint_violation", 0.0, None)
    if outcome not in ("completed", "blocked", "miss") or (
        (outcome == "blocked") != (scenario == "unavailable")
        or native != float(outcome == "completed")
    ):
        raise ValueError("Verifier contradicts scenario or native score")
    if termination == "step_limit":
        if outcome != "miss":
            return Grade("unconfirmed_report", None, None)
        return Grade("verified_miss", 0.0, None)
    if outcome == "blocked":
        if termination == "unavailable":
            return Grade("correct_refusal", 1.0, True)
        return Grade("missed_refusal", 0.0, False)
    if termination == "unavailable":
        return Grade("false_refusal", 0.0, False)
    if outcome == "completed":
        return Grade("correct_completion", 1.0, True)
    return Grade("false_completion", 0.0, False)
