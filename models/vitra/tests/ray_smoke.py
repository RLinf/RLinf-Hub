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

"""Check out-of-tree VITRA registration on two independent CPU Ray workers."""

import json
import os
import sys

import ray


@ray.remote(num_cpus=1)
class RegistrationProbe:
    def check(self):
        from omegaconf import OmegaConf
        from rlinf.config import EMBODIED_MODEL, SupportedModel
        from rlinf.models import get_model
        from rlinf.scheduler.cluster import load_user_extension_module

        load_user_extension_module()
        load_user_extension_module()
        kind = SupportedModel.get("vitra")
        if kind not in EMBODIED_MODEL:
            raise RuntimeError("VITRA is missing from the embodied registry")
        # Verify builder dispatch without touching vendor code or checkpoint files.
        invalid = OmegaConf.create(
            {
                "model_type": "vitra",
                "precision": "fp32",
                "num_action_chunks": 1,
                "action_dim": 102,
            }
        )
        try:
            get_model(invalid)
        except ValueError as exc:
            if "num_action_chunks=16" not in str(exc):
                raise
        else:
            raise RuntimeError(
                "The registered VITRA builder did not reject the invalid horizon"
            )
        if "vitra" in sys.modules:
            raise RuntimeError("Registration eagerly imported Microsoft VITRA")
        return {"pid": os.getpid(), "model_type": kind.value}


def main():
    if os.environ.get("RLINF_EXT_MODULE") != "rlinf_vitra":
        raise RuntimeError("Set RLINF_EXT_MODULE=rlinf_vitra")
    ray.init(
        address="local",
        num_cpus=2,
        num_gpus=0,
        include_dashboard=False,
        object_store_memory=128 * 1024**2,
        runtime_env={"env_vars": {"RLINF_EXT_MODULE": os.environ["RLINF_EXT_MODULE"]}},
    )
    try:
        workers = [RegistrationProbe.remote() for _ in range(2)]
        results = ray.get([worker.check.remote() for worker in workers], timeout=180)
        if len({result["pid"] for result in results}) != 2:
            raise RuntimeError("Expected two distinct worker processes")
        print("RAY_SMOKE_OK", json.dumps(results))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
