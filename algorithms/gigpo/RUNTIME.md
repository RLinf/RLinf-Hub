# Run GiGPO on ALFWorld

[English](RUNTIME.md) | [简体中文](RUNTIME.zh-CN.md)

This guide covers environment setup, configuration checks, single-GPU ALFWorld updates with RLinf's native FSDP2 Actor, output inspection, and recorded smoke results. Use a Linux host and complete installation and CPU checks before allocating a GPU. The verified runtime environment uses Python `3.11`, PyTorch `2.11.0+cu128`, Transformers `4.51.1`, and Ray `2.50.0`.

## 1. Prepare RLinf

Start in the `RLinf-Hub` repository root and choose a workspace directory outside the repository for dependencies, assets, and outputs:

```bash
export GIGPO_HUB_ROOT="$PWD"
export GIGPO_WORKSPACE="$HOME/rlinf-gigpo-workspace"
mkdir -p "$GIGPO_WORKSPACE"
```

Because this recipe uses Hugging Face generation and native FSDP2 without SGLang or vLLM, you can install the pinned RLinf `agentic` Python environment directly with `uv` (which avoids `manylinux_2_34` SGLang wheels on glibc 2.31 hosts):

```bash
git clone https://github.com/RLinf/RLinf.git "$GIGPO_WORKSPACE/RLinf"
git -C "$GIGPO_WORKSPACE/RLinf" checkout db0a529cefa2e2423d9f08adc0f52751750a02c2
cd "$GIGPO_WORKSPACE/RLinf"
uv venv --seed --python 3.11 .venv-gigpo
source .venv-gigpo/bin/activate
uv sync --extra agentic --active
export RLINF_EXPECTED_ROOT="$PWD"
cd "$GIGPO_HUB_ROOT"
```

On glibc >= 2.34 hosts where you also want the full RLinf Agent & LLM stack, follow the pinned [RLinf installation guide](https://github.com/RLinf/RLinf/blob/db0a529cefa2e2423d9f08adc0f52751750a02c2/docs/source-en/rst_source/start/installation.rst) inside `$GIGPO_WORKSPACE/RLinf`: run `bash requirements/install.sh agentic --engine sglang --venv .venv-gigpo` (pass `--no-root` only when system prerequisites are already installed), then run `source .venv-gigpo/bin/activate`, `export RLINF_EXPECTED_ROOT="$PWD"`, and `cd "$GIGPO_HUB_ROOT"`.

To reuse an existing compatible environment and checkout, set both paths and activate the virtual environment:

```bash
export RLINF_EXPECTED_ROOT="<absolute-path-to-pinned-RLinf>"
source "<absolute-path-to-compatible-venv>/bin/activate"
```

Verify the RLinf commit, save a dependency snapshot, and preview the runtime extras before installing (resolve any conflict if the dry-run plan would replace your PyTorch build):

```bash
export RLINF_EXPECTED_SHA=db0a529cefa2e2423d9f08adc0f52751750a02c2
test "$(git -C "$RLINF_EXPECTED_ROOT" rev-parse HEAD)" = "$RLINF_EXPECTED_SHA"
python -m pip freeze > "$GIGPO_WORKSPACE/dependencies-before.txt"
python -m pip install --dry-run -r algorithms/gigpo/requirements.txt
```

The extras in `algorithms/gigpo/requirements.txt` install `alfworld==0.4.2`, `textworld==1.8.0`, and `gymnasium==0.29.1`, while `torchvision` comes from the RLinf base environment. Once the plan is compatible, install:

```bash
python -m pip install -r algorithms/gigpo/requirements.txt
```

## 2. Prepare the Reference, Checkpoint, and Game

From the `RLinf-Hub` root, clone the pinned `langfengQ/verl-agent` checkout (required at runtime by ALFWorld rollouts for `agent_system.environments.*` and `config_tw.yaml`, and also used by parity tests), download TextWorld ALFWorld assets (THOR assets are unnecessary), and download the pinned `Qwen/Qwen2.5-1.5B-Instruct` checkpoint. If you already have these assets locally, export the same variables to their paths while keeping the pinned revisions:

```bash
git clone https://github.com/langfengQ/verl-agent.git "$GIGPO_WORKSPACE/GiGPO"
git -C "$GIGPO_WORKSPACE/GiGPO" checkout 20bd331bdbc9026a5668e11362178e10ab7400c8
export GIGPO_REFERENCE_ROOT="$GIGPO_WORKSPACE/GiGPO"
export ALFWORLD_DATA="$GIGPO_WORKSPACE/alfworld"
alfworld-download --data-dir "$ALFWORLD_DATA"
export GIGPO_MODEL_PATH="$GIGPO_WORKSPACE/Qwen2.5-1.5B-Instruct"
python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306", local_dir=os.environ["GIGPO_MODEL_PATH"])'
export GIGPO_GAMEFILE="$ALFWORLD_DATA/json_2.1.1/valid_seen/pick_and_place_simple-Book-None-SideTable-329/trial_T20190908_050633_745514/game.tw-pddl"
test -f "$GIGPO_GAMEFILE"
```

The validated checkpoint is [Qwen/Qwen2.5-1.5B-Instruct revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306), paired with the book task above. Different models or games may fail the baseline win check in `online_alfworld.py`.

## 3. Register and Check the Configurations

From the `RLinf-Hub` root, export `PYTHONPATH` and `RLINF_EXT_MODULE` and verify idempotent registration and CLI help:

```bash
export GIGPO_OUTPUT_DIR="$GIGPO_WORKSPACE/native-run"
export PYTHONPATH="$RLINF_EXPECTED_ROOT:$PWD/algorithms/gigpo:$GIGPO_REFERENCE_ROOT:$GIGPO_REFERENCE_ROOT/agent_system/environments/env_package/alfworld${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=gigpo.runtime
python -c 'import gigpo.runtime; gigpo.runtime.register(); gigpo.runtime.register(); print("registration PASS")'
python -m gigpo.scripts.native_alfworld --help
```

Expect `registration PASS` followed by CLI usage. Next, compose and resolve all three Hydra configs without loading a model:

```bash
python - <<'PY'
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
with initialize_config_dir(version_base=None, config_dir=str(Path("algorithms/gigpo/configs").resolve())):
    for name in ("native_alfworld", "online_alfworld", "grpo_comparison"):
        cfg = compose(config_name=name)
        OmegaConf.resolve(cfg)
        print(name, cfg.algorithm.adv_type, cfg.algorithm.group_size, cfg.actor.fsdp_config.strategy)
PY
```

Expect `native_alfworld gigpo 16 fsdp2`, `online_alfworld gigpo 8 fsdp2`, and `grpo_comparison grpo_dynamic 8 fsdp2`. Registration selects `adv_type: gigpo` while policy loss uses RLinf's native `loss_type: actor`.

[native_alfworld.yaml](configs/native_alfworld.yaml) overlays [online_alfworld.yaml](configs/online_alfworld.yaml). Key settings across both configs:

| Setting | `native_alfworld.yaml` | `online_alfworld.yaml` base |
|---|---|---|
| `algorithm.group_size` | `16` episodes per group | `8` episodes per group |
| `gigpo.rollout_mode`, `gigpo.rollout_step_cap` | `constrained`, `10` turns | `free_form`, `50` turns |
| `gigpo.rollout_device` | `auto` | set by CLI (`auto` on GPU, `cpu` for `--updates 0`) |
| `algorithm.gamma`, `gigpo_mode`, `step_advantage_w` | `0.9`, `mean_norm`, `0.5` | `0.9`, `mean_norm`, `0.5` |
| `algorithm.sampling_params.temperature`, `repetition_penalty` | `1.0`, `1.0` (strictly enforced so rollout and Actor match) | `1.0`, `1.0` |
| `actor.optim.optimizer`, `lr`, `clip_grad` | `sgd`, `1e-5`, `1.0` | `sgd`, `1e-5`, `1.0` |
| `algorithm.ratio_clip_eps`, `normalize_advantages`, `kl_beta`, `reinpp_kl_beta` | `0.2`, `false`, `0.0`, `0.0` | `0.2`, `false`, `0.0`, `0.0` |
| `gigpo.invalid_action_penalty_coef`, `history_length` | `0.1`, `4` observations | `0.1`, `4` observations |
| `actor.model.seq_length`, `data.max_prompt_length` | `4096`, `3500` tokens | `4096`, `3500` tokens |
| `actor.micro_batch_size`, `actor.pack_traj` | `1`, `false` | `1`, `false` |

Override `GIGPO_SEED` (default `2026`) or `GIGPO_STEP_ADVANTAGE_W` (default `0.5`) via environment variables before launch. For other changes, copy a YAML file inside `algorithms/gigpo/configs/` and pass its path to `--config`.

## 4. Run One Update

In a fresh GPU shell (such as a Slurm allocation exposing one GPU), activate your virtual environment and export all required variables from the `RLinf-Hub` root:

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
```

### Native `ReasoningRunner` Entry

Launch one grouped ALFWorld update with RLinf's native `ReasoningRunner` (16 legal-command-constrained episodes, 10-turn cap, one Actor rank and one HF rollout worker on one GPU):

```bash
python -m gigpo.scripts.native_alfworld --config algorithms/gigpo/configs/native_alfworld.yaml
```

Key runtime behavior:

- **Outputs:** writes `native_summary.json` (`steps: 1` and synchronization receipt at policy version `0`), `cleanup_report.json`, and a `step-0-g0/` directory holding tokens, behavior logprobs, manifests, and raw Anchor provenance.
- **Preflight validation:** both `native_alfworld.py` and `online_alfworld.py` validate required bounds before launch (`critic.use_critic_model=false`, SGD settings, estimator registration, sampling parameters, and sequence/batch limits).
- **Custom sampling adapters:** see [FREE_FORM_RUNTIME.md](FREE_FORM_RUNTIME.md) to reuse the free-form HF sampler in another environment.

### Online Measurement CLI and GRPO Comparison

Run the measurement harness on one GPU for a free-form baseline, fresh training updates, and same-seed post-evaluation:

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/online_alfworld.yaml --output "$GIGPO_WORKSPACE/online-run" --baseline-groups 1 --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

- Use an unused output directory for each run. Each baseline group contains 8 episodes; a baseline with zero wins stops with `BLOCKED_MODEL_CAPABILITY`.
- Accepted limits: `1..16` baseline groups, `0..20` updates, and `1..50` turns. `--updates 0` runs a CPU capability baseline (loads the model and environment without starting the GPU Actor).
- `--precision bf16` runs BF16 compute with FP32 master parameters and gradient reduction; `--precision fp32` runs FP32 end to end. Both Actor and rollout use RLinf's native attention resolver (SDPA in the verified environment).

To run the native GRPO comparison with identical assets, seed, precision, and update count:

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/grpo_comparison.yaml --output "$GIGPO_WORKSPACE/grpo-run" --baseline-groups 1 --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

[grpo_comparison.yaml](configs/grpo_comparison.yaml) selects `grpo_dynamic` with `advantage_mode: trajectory` while keeping rollout, optimizer, and loss settings identical (`GIGPO_ESTIMATOR=grpo` on `online_alfworld.yaml` selects the same native estimator).

## 5. Inspect Outputs and Checkpoints

`online_alfworld.py` writes `resolved_config.yaml`, `summary.json`, raw trajectories, Actor batches, and manifests. Verify these fields before accepting a run:

| Output | What to check |
|---|---|
| Run status and baseline / post-eval `wins` | Gate outcome and measured task successes |
| `effective_updates`, gradients, and parameter deltas | Finite nonzero optimization steps |
| Policy versions and synchronization receipts | Rollout and Actor weight agreement (`max_weight_error`) |
| Logprob error diagnostics | Sampled-policy versus Actor logprob discrepancy |
| `runtime_source_sha256` and `resolved_config.yaml` | Exact package source hashes and reproduction inputs |

To export final model and optimizer state, set `gigpo.save_final_checkpoint: true` in a copied YAML config (`false` by default). The run writes native FSDP checkpoints under `<output>/checkpoint` (`model_state_dict/full_weights.pt` and `dcp_checkpoint/`) and records the path and policy version in `summary.json`.

Batch and manifest guarantees enforced by the producer and adapter:

- **Anchors and rewards:** episode membership and turn caps are declared before collection; Anchor identity uses raw pre-action observations; `rewards` repeats episode returns while `step_rewards` preserves `10 × won` with invalid-action costs tracked separately.
- **Token alignment:** `response_mask` excludes prompt and padding tokens, and response token `j` aligns with logits at `j - 1`.
- **Manifest versions and termination codes:** manifest v1 requires natural terminal episodes; manifest v2 accepts complete capped prefixes. Codes `1`, `2`, and `3` denote observed success, independently observed failure, and complete capped prefix; environment termination, truncation, and model EOS stay distinct.

## Reuse and Replay

Reuse a version-0 baseline while collecting fresh training groups:

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/online_alfworld.yaml --output "$GIGPO_WORKSPACE/online-reuse" --baseline-groups 1 --baseline-artifact "$GIGPO_WORKSPACE/online-run/baseline-0" --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

- Pass one distinct version-0 artifact directory per baseline group (multiple paths follow the same flag).
- Model path, generation mode, precision, and attention backend must match (older artifacts without backend metadata default to `eager`).
- For an optimizer replay check, replace `--baseline-artifact` with `--replay-artifact`, keep `--updates 1`, and supply one distinct artifact per rollout group. Replay loads tensor-only payloads with `weights_only=True`, is mutually exclusive with `--baseline-artifact`, and exits with `REPLAY_VALIDATION_PASS` and `fresh_online_learning: false`.

## Troubleshooting

| Symptom | Action |
|---|---|
| Import failure or missing `alfworld-download` | Activate the target environment and install runtime extras there. Environments sharing a base via `.pth` can expose packages without console scripts; reuse downloaded assets or install into a writable venv. |
| Core revision or asset check fails | Check `RLINF_EXPECTED_ROOT`, `GIGPO_REFERENCE_ROOT`, checkpoint revision, and `GIGPO_GAMEFILE`. |
| `BLOCKED_MODEL_CAPABILITY` | Inspect baseline trajectories and `wins`; verify the selected task and checkpoint before increasing `--baseline-groups`. |
| Existing output directory | Choose an unused output path so prior outputs stay intact. |
| Replay or manifest rejection | Match model, mode, precision, attention backend, complete group membership, and termination/cap records. |
| CUDA memory or worker failure | Keep the logs and `summary.json`, verify GPU allocation and batch settings, fix the cause, and rerun in an unused output directory. |

## Verification

Complete CPU setup and test-dependency installation steps (including `pip freeze` and `--dry-run`) are in [README.md](README.md). After installing `algorithms/gigpo/requirements-test.txt` and setting `PYTHONPATH`, `RLINF_EXPECTED_ROOT`, `GIGPO_REFERENCE_ROOT`, and `RLINF_EXT_MODULE=gigpo.runtime`, run the full CPU test and integration suite from the `RLinf-Hub` root:

```bash
GIGPO_REQUIRE_REFERENCE_PARITY=1 python -m pytest -q algorithms/gigpo/tests algorithms/gigpo/integration_tests
```

All tests pass with exit code `0` and execute the required upstream reference checks. The bundled ALFWorld fixture (`algorithms/gigpo/tests/fixtures/alfworld_success.json`) supplies four deterministic scripted walkthrough episodes for adapter regression testing, and the config tests load shipped YAML files with temporary asset paths without loading model weights.

To test against your own recorded artifacts, export `GIGPO_SUCCESS_ARTIFACT` to a four-success directory containing `summary.json` and `trajectories.jsonl` and `GIGPO_PRODUCTION_CONFIG` to a saved `resolved_config.yaml`, then rerun `pytest`.

## Recorded Results

### Single-GPU Native `ReasoningRunner` Smoke (Verified Release)

- **Setup:** 1 × NVIDIA A40, `Qwen/Qwen2.5-1.5B-Instruct`, FP32/SDPA, 32 episodes per group, 20-turn cap, 2 consecutive updates.
- **Outcomes:** step 0 recorded 8 natural wins and 24 cap truncations; step 1 recorded 4 wins and 28 truncations.
- **Signals:** both steps produced finite nonzero GiGPO advantages and gradients, updated parameters, and exact 339-tensor weight synchronization. Maximum behavior-to-Actor logprob errors were `0.00007820` (step 0) and `0.00006151` (step 1), below the `0.0002` limit. Normal `ReasoningRunner` exit, worker cleanup, and two-cycle GPU release/reinitialization passed.

### Pre-Refactor Prototype Measurements (Reference Only)

A pre-refactor prototype (including a separate two-GPU implementation absent from this single-GPU release) passed 181 CPU and real-artifact tests with zero skips and completed the following `Qwen/Qwen2.5-1.5B-Instruct` runs:

| Run | Observed result |
|---|---|
| Single GPU, BF16, 10 fresh updates | 10/10 effective updates; policy version 10; exact synchronization of 339 tensors; max/mean logprob error `0.684973240` / `0.023720798`; wins `3/8` before and `2/8` after |
| Dual GPU, BF16, fresh update (separate prototype) | Nonzero gradients and parameter changes on both ranks; exact synchronization; max logprob error `0.599838495` / `0.441101074`; wins `4/16` before and `4/16` after |
| BF16 GiGPO / native GRPO replay control | Byte-identical Actor input and identical logprob diagnostics: max `0.476049900`, mean `0.023549408` across 33,919 valid tokens |
| Native HF / FSDP BF16 diagnostic | Identical full forwards with SDPA; KV-cache-to-full-forward max errors `0.128802` / `0.143326` alongside native normalization errors `0.132294` / `0.144482` |

A separate single-GPU A800 FP32 run also measured gradient norm `7.8687615`, max parameter delta `9.23872e-7`, exact 339-tensor synchronization, and `3/16` wins before and after.

### Scope Notes on Recorded Numbers

- All recorded GPU runs are short engineering smoke checks that validate credit assignment, weight synchronization, and optimization mechanics; task-level learning curves and paper-level benchmarks are not included here.
- BF16 KV-cache decoding and full-sequence training forwards diverge numerically even under matching weights and dtypes, so keep full token logprob diagnostics and validate each checkpoint and hardware target separately.
- The native GRPO control shares this integration's rollout and Actor stack to isolate the advantage estimator.
