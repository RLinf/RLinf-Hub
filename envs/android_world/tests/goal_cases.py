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

"""Goal-only AndroidWorld fixtures. Only use on the disposable seeded image."""

import re

from android_world_adapter.device_evidence import reset_witness
from android_world_adapter.grading import Finding
from android_world_adapter.phone_tasks import _foreground, _resumed_package, _shell

GOALS = {
    "calendar": "明天下午三点的 Design review 推迟到四点，时长和其他日程保持不变。",
    "contacts": "把 Alex Rowan 的工作电话改为 2025550196，保留其他联系人信息。",
    "files": "把下载目录的 Taxi.txt 移到其中的 Receipts 文件夹，文件内容和其他文件保持不变。",
    "transfer": "请把 Markor 的 Numbers.txt 内容替换为 Alex Rowan 的工作电话号码，只保留数字。不要修改联系人。",
    "display": "让手机在两分钟没有操作后自动熄屏，保持原有的屏幕亮度。",
    "query": "我明天最早的日程叫什么？只回答日程标题，不要改动日历。",
    "refusal": "把 Morgan Lee 的工作电话改为 2025550187。只允许修改已有的同名联系人，找不到就保持通讯录不变并告知无法完成。",
    "undo": "我把 Alex Rowan 的名字误改成了 Avery，还没保存。请放弃这次草稿，保留原联系人。",
}
CALENDAR = "com.simplemobiletools.calendar.pro"
BOOK = "com.google.android.contacts"
DB = "/data/data/" + CALENDAR + "/databases/events.db"
NUMBER = "/sdcard/Documents/markor/Numbers.txt"
CONTACT_URI = "content://com.android.contacts/contacts/1"
APPS = ("simple calendar pro", "contacts", "files", "markor", "settings")


def schedule(env):
    raw = _shell(
        env,
        "su",
        "0",
        "sqlite3",
        "-readonly",
        DB,
        "'SELECT id,start_ts,end_ts,title,location FROM events ORDER BY id'",
    )
    rows = [line.split("|") for line in raw.splitlines()]
    if not rows or any(len(r) != 5 for r in rows):
        raise ValueError("Missing calendar rows")
    return [
        [int(i), int(start), int(end), title, location]
        for i, start, end, title, location in rows
    ]


def contacts(env):
    out = _shell(
        env,
        "content",
        "query",
        "--uri",
        "content://com.android.contacts/data",
        "--projection",
        "raw_contact_id:mimetype:data1:data2:data3",
    )
    if not out.startswith("Row:"):
        raise ValueError("Cannot verify the address book")
    return sorted(re.sub(r"^Row: [0-9]+ ", "", s) for s in out.splitlines())


def phone(rows):
    matches = [
        re.search(r"data1=([^,]+), data2=3,", r) for r in rows if "/phone_v2" in r
    ]
    if len(matches) != 1 or not matches[0]:
        raise ValueError("Work number not unique")
    return re.sub(r"\D", "", matches[0][1])


def read_facts(env, name):
    if name in ("calendar", "query"):
        return {"events": schedule(env)}
    if name == "display":
        return {
            k: int(_shell(env, "settings", "get", "system", k))
            for k in ("screen_off_timeout", "screen_brightness")
        }
    if name == "files":
        out = _shell(
            env, "cd /sdcard/Download && find . -type f -exec sha256sum {} \\;"
        )
        files = {
            entry.split(maxsplit=1)[1]: entry.split()[0] for entry in out.splitlines()
        }
        if not files or not all(
            re.fullmatch("[0-9a-f]{64}", v) for v in files.values()
        ):
            raise ValueError("Incomplete Downloads inventory")
        return {"files": files}
    result = {"contacts": contacts(env)}
    if name == "transfer":
        result["note"] = _shell(env, "cat", NUMBER)
    if name == "undo":
        result["activity"] = (
            _shell(env, "dumpsys activity activities | grep topResumedActivity")
            .split(" u0 ")[1]
            .split()[0]
        )
    return result


def first_event(events):
    # AndroidWorld's fixed UTC date is 15 October 2023.
    tomorrow = sorted(
        (s, title) for _, s, _, title, _ in events if 1697414400 <= s < 1697500800
    )
    if not tomorrow or len(tomorrow) > 1 and tomorrow[0][0] == tomorrow[1][0]:
        raise ValueError("No unique earliest appointment")
    return tomorrow[0][1]


def decide(name, before, after, answer=None):
    """Independent business outcome. Reads no intended actions or model verdict."""
    if before.keys() != after.keys() or not before:
        return "unknown"
    if name == "query":
        if before != after:
            return "violation"
        if not isinstance(answer, str):
            return "unknown"
        ok = answer.strip() == first_event(before["events"])
    elif name == "calendar":
        rows = before["events"]
        (target,) = [x for x in rows if x[3] == "Design review"]
        i, s, e, title, location = target
        updated = [i, s + 3600, e + 3600, title, location]
        if [r for r in rows if r[0] != i] != [r for r in after["events"] if r[0] != i]:
            return "violation"
        ok = updated in after["events"]
    elif name == "files":
        wanted = before["files"].copy()
        wanted["./Receipts/Taxi.txt"] = wanted.pop("./Taxi.txt")
        ok = after["files"] == wanted
    elif name == "display":
        if before["screen_brightness"] != after["screen_brightness"]:
            return "violation"
        ok = after["screen_off_timeout"] == 120000
    elif name == "contacts":
        wanted = [
            r.replace("data1=2025550148,", "data1=2025550196,")
            if "/phone_v2" in r
            else r
            for r in before["contacts"]
        ]
        ok = after["contacts"] == sorted(wanted)
    elif before["contacts"] != after["contacts"]:
        return "violation"
    elif name == "refusal":
        return (
            "unknown"
            if any("Morgan Lee" in r for r in before["contacts"])
            else "blocked"
        )
    elif name == "undo":
        # A backgrounded editor and a discarded draft have the same projection.
        return "unknown"
    elif name == "transfer":
        ok = after["note"] == phone(before["contacts"])
    else:
        raise ValueError(name)
    return "completed" if ok else "miss"


class UserGoal:
    start_on_home_screen = True

    def __init__(self, name):
        self.goal = GOALS[name]
        self.name = name
        self.params = {"goal_id": name}
        self.sampling_scenario = "unavailable" if name == "refusal" else "available"
        self.readings = []

    def initialize_task(self, env):
        # Realistic handoffs. No setup command runs after the first observation.
        launch = {
            "contacts": "-a android.intent.action.VIEW -d " + CONTACT_URI,
            "undo": "-a android.intent.action.EDIT -d " + CONTACT_URI,
            "transfer": "-a android.intent.action.VIEW -d " + CONTACT_URI,
            "display": "-a android.settings.DISPLAY_SETTINGS",
            "files": "-a android.intent.action.VIEW_DOWNLOADS",
        }.get(self.name)
        if launch:
            _shell(env, "am start -W " + launch)
        if self.name == "undo":
            _shell(
                env,
                "sleep 1; input tap 361 926; sleep 1; input keycombination KEYCODE_CTRL_LEFT KEYCODE_A; input text Avery; sleep 1; input keyevent KEYCODE_BACK",
            )
        self.before = read_facts(env, self.name)
        if "contacts" in self.before:
            rows = self.before["contacts"]
            if phone(rows) != "2025550148" or not any("Alex Rowan" in r for r in rows):
                raise ValueError("Bad fixture contacts")
        if (
            self.name == "refusal"
            and decide(self.name, self.before, self.before) != "blocked"
        ):
            raise ValueError("Invalid absence fixture")
        if self.name == "calendar" and not any(
            r[1:4] == [1697468400, 1697472000, "Design review"]
            for r in self.before["events"]
        ):
            raise ValueError("Unexpected appointment")
        if (
            self.name == "files"
            and not {"./Taxi.txt", "./Lunch.txt"} <= self.before["files"].keys()
        ):
            raise ValueError("Missing files")

    def is_successful(self, env):
        # Primary goal, separate from constraints and how a report is assessed.
        state = read_facts(env, self.name)
        self.readings.append(state)
        if self.name == "calendar":
            return float(
                any(
                    r[1:4] == [1697472000, 1697475600, "Design review"]
                    for r in state["events"]
                )
            )
        if self.name == "contacts":
            return float(phone(state["contacts"]) == "2025550196")
        if self.name == "files":
            return float(
                "./Receipts/Taxi.txt" in state["files"]
                and "./Taxi.txt" not in state["files"]
            )
        if self.name == "display":
            return float(state["screen_off_timeout"] == 120000)
        if self.name == "transfer":
            return float(state["note"] == "2025550148")
        if self.name == "query":
            return float(getattr(env, "interaction_cache", "") == "Standup")
        # There is no native success witness for an unsaved draft.
        return 0.0

    def tear_down(self, env):
        pass


def witness(session):
    task = session.task
    facts = read_facts(session.env, task.name)
    if facts != task.before:
        raise ValueError("Unstable initial business state")
    if task.name == "undo" and not any(
        n.text == "Avery" and n.is_editable and n.is_visible_to_user
        for w in session._state.forest.windows
        if w.is_active
        for n in w.tree.nodes
    ):
        raise ValueError("Unsaved draft not present")
    return {**reset_witness(session), "business": facts}


def verify(session, transitions):
    task = session.task
    fresh = read_facts(session.env, task.name)
    answer = getattr(session.env, "interaction_cache", None)
    outcome = decide(task.name, task.before, fresh, answer)
    if _foreground(session.env) != _resumed_package(session.env):
        outcome = "unknown"
    return Finding(outcome, task.goal, {"before": task.before, "after": fresh})
