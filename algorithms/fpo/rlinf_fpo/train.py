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

"""Launch the upstream embodied trainer with FPO registered in the driver."""

import os

if __name__ == "__main__":
    from examples.embodiment.train_embodied_agent import main

    from rlinf_fpo import register

    os.environ.setdefault("RLINF_EXT_MODULE", "rlinf_fpo")
    register()
    main()
