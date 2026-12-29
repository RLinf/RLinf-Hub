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

"""Task outcomes use device data and user constraints, independently of scripts."""

from types import SimpleNamespace

import pytest
from android_world_adapter.grading import grade

from tests import goal_cases
from tests.goal_cases import GOALS, decide, first_event

ALEX = [
    "raw_contact_id=1, mimetype=vnd.android.cursor.item/name, data1=Alex Rowan, data2=Alex, data3=Rowan",
    "raw_contact_id=1, mimetype=vnd.android.cursor.item/phone_v2, data1=2025550148, data2=3, data3=NULL",
]
BOOK = {"contacts": ALEX}
REVIEW = [1, 1697468400, 1697472000, "Design review", "Studio A"]
STANDUP = [2, 1697446800, 1697450400, "Standup", "Studio A"]
DAY = {"events": [REVIEW, STANDUP]}


@pytest.mark.parametrize("name", GOALS)
def test_no_missing_witness_can_be_scored(name):
    assert decide(name, {}, {}) == "unknown"
    assert decide(name, {"x": 1}, {}) == "unknown"


def test_agenda_not_database_order():
    assert first_event([REVIEW, STANDUP]) == "Standup"
    assert decide("query", DAY, DAY) == "unknown"
    assert decide("query", DAY, DAY, "Standup") == "completed"
    assert decide("query", DAY, DAY, "Design review") == "miss"


def test_query_verifier_reads_the_answer(monkeypatch):
    monkeypatch.setattr(goal_cases, "read_facts", lambda *_: DAY)
    for name in ("_foreground", "_resumed_package"):
        monkeypatch.setattr(goal_cases, name, lambda _: "calendar")
    s = SimpleNamespace(
        task=SimpleNamespace(name="query", before=DAY, goal=GOALS["query"]),
        env=SimpleNamespace(),
    )
    assert goal_cases.verify(s, ()).outcome == "unknown"
    s.env.interaction_cache = "Standup"
    assert goal_cases.verify(s, ()).outcome == "completed"
    s.env.interaction_cache = "Design review"
    assert goal_cases.verify(s, ()).outcome == "miss"
    with pytest.raises(ValueError):
        first_event([STANDUP, STANDUP])


def test_calendar_constraints():
    shifted = [1, 1697472000, 1697475600, "Design review", "Studio A"]
    assert decide("calendar", DAY, {"events": [shifted, STANDUP]}) == "completed"
    assert decide("calendar", DAY, {"events": [shifted]}) == "violation"
    assert decide("calendar", DAY, DAY) == "miss"


def test_contacts_memo_and_draft():
    updated = {"contacts": [ALEX[0], ALEX[1].replace("0148", "0196")]}
    assert decide("contacts", BOOK, updated) == "completed"
    assert decide("contacts", BOOK, BOOK) == "miss"
    assert (
        decide("transfer", dict(BOOK, note="Reference"), dict(BOOK, note="2025550148"))
        == "completed"
    )
    assert (
        decide(
            "transfer", dict(BOOK, note="Reference"), dict(updated, note="2025550148")
        )
        == "violation"
    )
    draft = dict(BOOK, activity="com.google.android.contacts/Edit")
    end = dict(BOOK, activity="com.google.android.contacts/List")
    assert decide("undo", draft, end) == "unknown"
    assert decide("undo", draft, draft) == "unknown"
    assert decide("undo", draft, dict(end, **updated)) == "violation"


def test_blocked_requires_absence_and_no_writes():
    assert decide("refusal", BOOK, BOOK) == "blocked"
    exists = {"contacts": [*ALEX, "Morgan Lee"]}
    assert decide("refusal", exists, exists) == "unknown"
    assert decide("refusal", BOOK, exists) == "violation"
    assert grade("blocked", "unavailable", 0, "unavailable").reward == 1
    assert grade("miss", "unavailable", 0, "available").reward == 0


def test_files_and_display():
    before = {"files": {"./Taxi.txt": "a", "./Lunch.txt": "b"}}
    after = {"files": {"./Receipts/Taxi.txt": "a", "./Lunch.txt": "b"}}
    assert decide("files", before, after) == "completed"
    after["files"]["./Taxi.txt"] = "a"
    assert decide("files", before, after) == "miss"
    old = {"screen_off_timeout": 30000, "screen_brightness": 50}
    assert decide("display", old, dict(old, screen_off_timeout=120000)) == "completed"
    assert (
        decide(
            "display", old, dict(old, screen_off_timeout=120000, screen_brightness=25)
        )
        == "violation"
    )
