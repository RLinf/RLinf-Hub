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

"""Exercise native coordinate dispatch and reject unsafe model output."""

import pytest

from android_world_adapter import AndroidWorldSession
from android_world_adapter.vlm_step import parse_click
from tests.test_session import WifiDevice, WifiTask


def test_pixel_click_dispatch():
    device = WifiDevice()
    with AndroidWorldSession(device, WifiTask()) as session:
        session.reset()
        action = parse_click("[15, 0]", (16, 8))
        transition = session.step(action)
        assert transition.action_error is None
        assert device.taps == [(15, 0)]


@pytest.mark.parametrize(
    "reply",
    ["[16, 0]", "[-1, 1]", "[1, 8]", "[true, 1]", "[1, 0.5]", "[1, 2]\n[3, 4]", "[1]"],
)
def test_reject_invalid_pixels(reply):
    with pytest.raises(ValueError):
        parse_click(reply, (16, 8))
