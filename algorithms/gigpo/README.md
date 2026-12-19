# GiGPO

[English](README.md) | [简体中文](README.zh-CN.md)

This project integrates Group-in-Group Policy Optimization (GiGPO) with RLinf for ALFWorld training. It uses RLinf's dynamic advantage hook and native FSDP2 Actor with an ALFWorld/Hugging Face rollout adapter. The supported RLinf source revision is `db0a529cefa2e2423d9f08adc0f52751750a02c2`.

## Install

Create or activate the compatible RLinf environment and prepare the reference checkout, model and ALFWorld game as described in [RUNTIME.md](RUNTIME.md). From the RLinf-Hub root, install the project extras:

```bash
python -m pip install -r algorithms/gigpo/requirements.txt
```

## Run

After completing the environment and asset steps in [RUNTIME.md](RUNTIME.md), launch one bounded update on an allocated GPU:

```bash
export PYTHONPATH="$RLINF_EXPECTED_ROOT:$PWD/algorithms/gigpo:$GIGPO_REFERENCE_ROOT:$GIGPO_REFERENCE_ROOT/agent_system/environments/env_package/alfworld:${PYTHONPATH:-}"
export RLINF_EXT_MODULE=gigpo.runtime
export GIGPO_OUTPUT_DIR="$GIGPO_WORKSPACE/native-run"
python -m gigpo.scripts.native_alfworld --config algorithms/gigpo/configs/native_alfworld.yaml
```

The guide documents registration, configuration, output evidence, checkpoint reuse, and the native GRPO comparison.

## Verification

From the RLinf-Hub root, after setting the `PYTHONPATH` described in [RUNTIME.md](RUNTIME.md), run the CPU contract, math parity, and data transport tests:

The complete suite also needs the test-only TensorDict dependency and the pinned reference checkout on PYTHONPATH. Inspect the dry-run plan before installing; do not replace an existing Torch build. Required parity fails if source or reference dependencies are missing. Offline tests may skip optional reference checks when the flag is unset.

```bash
python -m pip freeze > dependencies-before-tests.txt
python -m pip install --dry-run -r algorithms/gigpo/requirements-test.txt
```

Inspect this test-dependency dry-run plan. If it would replace an existing Torch build, resolve the conflict first. Once compatible, install and test:

```bash
python -m pip install -r algorithms/gigpo/requirements-test.txt
GIGPO_REQUIRE_REFERENCE_PARITY=1 python -m pytest -q algorithms/gigpo/tests algorithms/gigpo/integration_tests
```

pytest should exit without failures and execute the required reference checks. Review skips separately.

The single-A40 native smoke passed two consecutive updates with real ALFWorld win/truncation returns, finite nonzero gradients, changed parameters, exact weight synchronization and cleanup/reinitialization. Maximum behavior/Actor logprob error was `0.00007820` against a `0.0002` limit. See [RUNTIME.md](RUNTIME.md) for the measured configuration and earlier results. The supported layout is one Actor rank and one HF rollout instance; pristine installation remains unverified.
