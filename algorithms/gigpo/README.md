# GiGPO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This directory integrates [Group-in-Group Policy Optimization (GiGPO, NeurIPS 2025)](https://arxiv.org/abs/2505.10978) from [langfengQ/verl-agent](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8) into RLinf for multi-turn ALFWorld training. It registers `adv_type: gigpo` through `RLINF_EXT_MODULE` and trains with RLinf's native FSDP2 Actor (`loss_type: actor`) and a Hugging Face ALFWorld rollout worker.

## Supported Scope

- **RLinf version:** commit `db0a529cefa2e2423d9f08adc0f52751750a02c2`
- **Upstream runtime & reference:** [langfengQ/verl-agent](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8) commit `20bd331bdbc9026a5668e11362178e10ab7400c8` (required at runtime by ALFWorld rollouts for `agent_system.environments.*` and `config_tw.yaml`, and also used by upstream parity tests)
- **Pinned checkpoint:** [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- **Registered hooks:** `adv_type: gigpo` via `RLINF_EXT_MODULE=gigpo.runtime` (paired with RLinf's native `loss_type: actor` and optional `adv_type: grpo_dynamic` comparison)
- **Capabilities:** single-GPU colocated ALFWorld training (one native FSDP2 Actor rank and one HF rollout worker) on Linux with SGD, plus reusable free-form HF sampling primitives documented in [FREE_FORM_RUNTIME.md](FREE_FORM_RUNTIME.md)
- **Limitations:** multi-GPU Actor sharding, checkpoint resume, packed/dynamic batching, and clean-environment GPU installation remain outside verified scope

## Directory Layout

```text
algorithms/gigpo/
├── README.md
├── README.zh-CN.md
├── RUNTIME.md                  # Full setup, launch, output inspection, and recorded runs
├── RUNTIME.zh-CN.md
├── FREE_FORM_RUNTIME.md        # Reusable HF free-form sampler interface for custom adapters
├── FREE_FORM_RUNTIME.zh-CN.md
├── requirements.txt            # Runtime extras layered on top of RLinf
├── requirements-test.txt       # Test-only TensorDict pin for upstream parity checks
├── configs/
│   ├── native_alfworld.yaml
│   ├── online_alfworld.yaml
│   └── grpo_comparison.yaml
├── gigpo/
│   ├── math/                   # Standalone GiGPO math and batch contract
│   ├── runtime/                # RLinf registration, FSDP2 Actor, ReasoningRunner, ALFWorld worker
│   └── scripts/                # Native Runner and online measurement CLI entry points
├── tests/                      # Offline CPU unit and reference-parity tests
└── integration_tests/          # RLinf registry, transport, Actor, and ALFWorld integration tests
```

## Install

Run all commands below from the `RLinf-Hub` repository root:

1. Prepare and activate a compatible RLinf environment following [RUNTIME.md](RUNTIME.md) section 1.
2. Install GiGPO's runtime extras (this installs `alfworld==0.4.2`, which provides `alfworld-download`, along with `textworld==1.8.0` and `gymnasium==0.29.1`):

```bash
python -m pip install -r algorithms/gigpo/requirements.txt
```

3. Clone the required `langfengQ/verl-agent` checkout (`GIGPO_REFERENCE_ROOT`, imported at runtime by ALFWorld rollouts for `agent_system.environments.*` and `config_tw.yaml`) and download the ALFWorld TextWorld game assets and `Qwen/Qwen2.5-1.5B-Instruct` checkpoint following [RUNTIME.md](RUNTIME.md) section 2.

## Run

After completing the environment and asset steps in [RUNTIME.md](RUNTIME.md), activate your RLinf virtual environment, export the required workspace, asset, and extension paths from the `RLinf-Hub` root, and launch one native `ReasoningRunner` update on a single allocated GPU:

```bash
export GIGPO_WORKSPACE="$HOME/rlinf-gigpo-workspace"
export RLINF_EXPECTED_ROOT="$GIGPO_WORKSPACE/RLinf"
export GIGPO_REFERENCE_ROOT="$GIGPO_WORKSPACE/GiGPO"
export ALFWORLD_DATA="$GIGPO_WORKSPACE/alfworld"
export GIGPO_MODEL_PATH="$GIGPO_WORKSPACE/Qwen2.5-1.5B-Instruct"
export GIGPO_GAMEFILE="$ALFWORLD_DATA/json_2.1.1/valid_seen/pick_and_place_simple-Book-None-SideTable-329/trial_T20190908_050633_745514/game.tw-pddl"
export GIGPO_OUTPUT_DIR="$GIGPO_WORKSPACE/native-run"
source "$RLINF_EXPECTED_ROOT/.venv-gigpo/bin/activate"
export PYTHONPATH="$RLINF_EXPECTED_ROOT:$PWD/algorithms/gigpo:$GIGPO_REFERENCE_ROOT:$GIGPO_REFERENCE_ROOT/agent_system/environments/env_package/alfworld${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=gigpo.runtime
python -m gigpo.scripts.native_alfworld --config algorithms/gigpo/configs/native_alfworld.yaml
```

A completed run writes `native_summary.json` with `steps: 1`, `cleanup_report.json`, and per-step artifacts under `$GIGPO_OUTPUT_DIR`. See [RUNTIME.md](RUNTIME.md) for configuration options, the `online_alfworld` measurement CLI, native GRPO comparison, and checkpoint export, and see [FREE_FORM_RUNTIME.md](FREE_FORM_RUNTIME.md) for integrating the free-form HF sampler into custom environments.

## Verification and Results

Run the offline CPU unit tests from the `RLinf-Hub` root (no RLinf runtime or extra test dependencies required):

```bash
PYTHONPATH="$PWD/algorithms/gigpo" pytest -q algorithms/gigpo/tests
```

To run the full CPU suite including upstream reference parity and RLinf integration tests, activate the RLinf virtual environment, install the test-only `tensordict` pin from `algorithms/gigpo/requirements-test.txt`, and set `GIGPO_REQUIRE_REFERENCE_PARITY=1` against the pinned `langfengQ/verl-agent` checkout (`GIGPO_REFERENCE_ROOT`; when unset, optional parity checks skip if the checkout or `tensordict` is absent). Save a package snapshot outside the repository and preview the plan before installing:

```bash
export GIGPO_WORKSPACE="${GIGPO_WORKSPACE:-$HOME/rlinf-gigpo-workspace}"
export RLINF_EXPECTED_ROOT="${RLINF_EXPECTED_ROOT:-$GIGPO_WORKSPACE/RLinf}"
mkdir -p "$GIGPO_WORKSPACE"
source "$RLINF_EXPECTED_ROOT/.venv-gigpo/bin/activate"
python -m pip freeze > "$GIGPO_WORKSPACE/dependencies-before-tests.txt"
python -m pip install --dry-run -r algorithms/gigpo/requirements-test.txt
```

Once the dry-run plan keeps your existing PyTorch build intact, install the test dependency and run both test suites from the `RLinf-Hub` root:

```bash
export GIGPO_WORKSPACE="${GIGPO_WORKSPACE:-$HOME/rlinf-gigpo-workspace}"
export RLINF_EXPECTED_ROOT="${RLINF_EXPECTED_ROOT:-$GIGPO_WORKSPACE/RLinf}"
export GIGPO_REFERENCE_ROOT="${GIGPO_REFERENCE_ROOT:-$GIGPO_WORKSPACE/GiGPO}"
source "$RLINF_EXPECTED_ROOT/.venv-gigpo/bin/activate"
python -m pip install -r algorithms/gigpo/requirements-test.txt
export PYTHONPATH="$RLINF_EXPECTED_ROOT:$PWD/algorithms/gigpo:$GIGPO_REFERENCE_ROOT:$GIGPO_REFERENCE_ROOT/agent_system/environments/env_package/alfworld${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=gigpo.runtime
GIGPO_REQUIRE_REFERENCE_PARITY=1 python -m pytest -q algorithms/gigpo/tests algorithms/gigpo/integration_tests
```

All tests pass with exit code `0` and zero skipped reference checks.

On a single NVIDIA A40 (FP32/SDPA, `Qwen/Qwen2.5-1.5B-Instruct`, 32 episodes per group, 20-turn cap), the native `ReasoningRunner` smoke test passed two consecutive updates with real ALFWorld win and cap-truncation returns, finite nonzero gradients, updated parameters, exact 339-tensor weight synchronization, and clean worker shutdown/reinitialization. Maximum behavior-to-Actor logprob discrepancy was `0.00007820` on step 0 and `0.00006151` on step 1 (within the `0.0002` check limit). See [RUNTIME.md](RUNTIME.md) for the complete measurement table and scope notes.
