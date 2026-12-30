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

"""Launch the QC recipe against a local RLinf checkout."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    """Set the extension import paths and forward arguments to Hydra."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rlinf_root", type=Path, help="path to the RLinf checkout")
    args, hydra_args = parser.parse_known_args()
    root = args.rlinf_root.resolve()
    embodied_path = root / "examples" / "embodiment"
    if not (embodied_path / "config").is_dir():
        parser.error(f"RLinf embodied config directory not found under {root}")

    project = Path(__file__).resolve().parent
    env = os.environ.copy()
    python_paths = [str(project), str(root)]
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    env["EMBODIED_PATH"] = str(embodied_path)
    env["RLINF_EXT_MODULE"] = "qc"
    result = subprocess.run(
        [sys.executable, str(project / "train.py"), *hydra_args],
        env=env,
        check=False,
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
