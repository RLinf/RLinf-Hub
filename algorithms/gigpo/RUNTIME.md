# Run GiGPO on ALFWorld

[English](RUNTIME.md) | [简体中文](RUNTIME.zh-CN.md)

This guide runs a bounded legal-command-constrained ALFWorld update with RLinf's native FSDP2 Actor. Use a Linux host; complete installation and CPU checks before allocating a GPU. The retained runtime environment uses Python 3.11, Torch 2.11.0+cu128, Transformers 4.51.1 and Ray 2.50.0.

## 1. Prepare RLinf

Start in the Hub repository root and choose a directory for dependencies, downloaded assets and outputs:

```bash
export GIGPO_HUB_ROOT="$PWD"
export GIGPO_WORKSPACE="$HOME/rlinf-gigpo-workspace"
mkdir -p "$GIGPO_WORKSPACE"
```

For a fresh base, the pinned [official installation guide](https://github.com/RLinf/RLinf/blob/db0a529cefa2e2423d9f08adc0f52751750a02c2/docs/source-en/rst_source/start/installation.rst) provides the Agent & LLM target. This installs the broader agentic stack; the recipe below uses HF generation. Run this only for a new environment:

```bash
git clone https://github.com/RLinf/RLinf.git "$GIGPO_WORKSPACE/RLinf"
git -C "$GIGPO_WORKSPACE/RLinf" checkout db0a529cefa2e2423d9f08adc0f52751750a02c2
cd "$GIGPO_WORKSPACE/RLinf"
bash requirements/install.sh agentic --engine sglang --venv .venv-gigpo
source .venv-gigpo/bin/activate
export RLINF_EXPECTED_ROOT="$PWD"
cd "$GIGPO_HUB_ROOT"
```

Alternatively, reuse a compatible environment and checkout. Replace the two `<absolute-path-...>` values with their existing locations:

```bash
export RLINF_EXPECTED_ROOT="<absolute-path-to-pinned-RLinf>"
source "<absolute-path-to-compatible-venv>/bin/activate"
```

The official installer can install system packages; use its `--no-root` option only if its system prerequisites are already available. The optional broad Agentic/SGLang install was blocked on the validation host (glibc 2.31; SGLang wheels required manylinux_2_34). GiGPO uses HF generation and does not require SGLang or vLLM. Its core-plus-extras dependency set passed a resolver dry-run on that host; the GPU tests used an existing compatible environment. A pristine installation and GPU run in that pristine environment remain unverified.

In either environment, verify the core revision and preview the extra dependencies before installing:

```bash
export GIGPO_OUTPUT_DIR="$GIGPO_WORKSPACE/native-run"
export RLINF_EXPECTED_SHA=db0a529cefa2e2423d9f08adc0f52751750a02c2
test "$(git -C "$RLINF_EXPECTED_ROOT" rev-parse HEAD)" = "$RLINF_EXPECTED_SHA"
python -m pip freeze > "$GIGPO_WORKSPACE/dependencies-before.txt"
python -m pip install --dry-run -r algorithms/gigpo/requirements.txt
```

Inspect the dry-run plan. If it would replace an existing Torch build, resolve the environment conflict before installation. Runtime extras include ALFWorld 0.4.2, TextWorld 1.8.0 and Gymnasium 0.29.1; torchvision comes from the compatible RLinf base. Once the plan is compatible, install:

```bash
python -m pip install -r algorithms/gigpo/requirements.txt
```

## 2. Prepare the reference, checkpoint and game

For new asset directories, run the following from the Hub root. With existing assets, export the same variables to those paths and retain the pinned revisions:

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

The checkpoint is [Qwen/Qwen2.5-1.5B-Instruct at revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306). The selected book task was used in validation. This recipe uses TextWorld assets; THOR is unnecessary. A different game or model can fail the success-baseline gate.

## 3. Register and check the configuration

From the Hub root, export the extension path for the driver and its workers:

```bash
export PYTHONPATH="$RLINF_EXPECTED_ROOT:$PWD/algorithms/gigpo:$GIGPO_REFERENCE_ROOT:$GIGPO_REFERENCE_ROOT/agent_system/environments/env_package/alfworld:${PYTHONPATH:-}"
export RLINF_EXT_MODULE=gigpo.runtime
python -c 'import gigpo.runtime; gigpo.runtime.register(); gigpo.runtime.register(); print("registration PASS")'
python -m gigpo.scripts.native_alfworld --help
```

Expect `registration PASS` followed by CLI usage. Check all three Hydra configurations without loading a model:

```bash
python - <<'PY'
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
with initialize_config_dir(version_base=None, config_dir=str(Path("algorithms/gigpo/configs").resolve())):
    for name in ("online_alfworld", "grpo_comparison", "native_alfworld"):
        cfg = compose(config_name=name)
        OmegaConf.resolve(cfg)
        print(name, cfg.algorithm.adv_type, cfg.algorithm.group_size, cfg.actor.fsdp_config.strategy)
PY
```

Expect `online_alfworld gigpo 8 fsdp2` `grpo_comparison grpo_dynamic 8 fsdp2`, and `native_alfworld gigpo 16 fsdp2`. Registration selects `adv_type: gigpo`; policy loss remains RLinf's native `loss_type: actor`. The entry point supplies its custom Actor and rollout worker through native WorkerGroup APIs.

The [online configuration](configs/online_alfworld.yaml) has these settings:

| Setting | Default / effect |
|---|---|
| `algorithm.group_size` | 8 episodes per group |
| `algorithm.gamma`, `gigpo_mode`, `step_advantage_w` | `0.9`, `mean_norm`, `0.5` |
| `algorithm.sampling_params.temperature`, `repetition_penalty` | Both are `1.0`; other values fail before model loading. Rollout explicitly overrides model generation defaults so training and behavior logprobs use the same distribution. |
| `actor.optim.lr`, `clip_grad` | SGD `1e-5`, gradient clip `1.0` |
| `ratio_clip_eps`, `normalize_advantages`, `kl_beta`, `reinpp_kl_beta` | `0.2`, `false`, `0.0`, `0.0` |
| `gigpo.invalid_action_penalty_coef` | `0.1` |
| `gigpo.history_length`, `rollout_step_cap` | 4 observations, at most 50 turns |
| `actor.model.seq_length`, `data.max_prompt_length` | 4096 and 3500 tokens |
| `actor.micro_batch_size`, `pack_traj` | `1`, `false` |

Set `GIGPO_SEED` (default `2026`) or `GIGPO_STEP_ADVANTAGE_W` (default `0.5`) before launch to change those values. Edit other settings in a copied YAML file in `algorithms/gigpo/configs/` and pass its path to `--config`. Packing, dynamic batching and cross-rank load balancing are unsupported.

## 4. Run one update

Use the environment and exports from steps 1–3 in the GPU shell. Repeat those setup steps if the scheduler opens a fresh shell; expose exactly the one GPU assigned to this run using the scheduler's device environment.

Use the native ReasoningRunner for grouped ALFWorld training on an allocated GPU. Its loop initializes workers, synchronizes FSDP buckets, receives environment returns and trains the Actor. The HF sampler supports one rollout instance and SGD; environment resume is unsupported.

```bash
export GIGPO_OUTPUT_DIR="$GIGPO_WORKSPACE/native-run"
python -m gigpo.scripts.native_alfworld --config algorithms/gigpo/configs/native_alfworld.yaml
```

A completed update writes `native_summary.json` with `steps: 1` and policy version `0` in its synchronization receipt. Each `step-0-g0/` directory retains tokens, behavior logprobs, manifests and raw Anchor provenance. Change `runner.max_steps` and other limits in a copied config in `algorithms/gigpo/configs/`.

The native ALFWorld config samples from the environment's legal commands, collects 16 episodes per group, and caps each episode at 10 turns. The Actor recomputes probabilities over the same legal-token support. A successful task still depends on the model selecting a valid action sequence.

The native entry validates its explicit critic, optimizer and bounded-run contracts. It intentionally does not call the pinned Core generic validator: that validator expects built-in rollout fields (including rollout.return_logprobs and runner.seq_length) absent from this custom HF worker recipe, rewrites batch sizes, and initializes Cluster. The measurement entry supplies those generic defaults before validation. Copied configurations must retain the shipped native schema; arbitrary Core reasoning configurations are outside this entry's supported scope.

The supported layout is one Actor rank and one HF rollout instance on one GPU. Both the native Runner and measurement CLI use the same single-rank weight-sync adapter; two-GPU execution is unsupported. The adapter reuses native ReasoningRunner execution with complete ALFWorld groups; full upstream AgentLoop parity is outside the verified scope.

On an allocated single GPU, run the measurement harness to check a successful baseline and paired evaluation:

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/online_alfworld.yaml --output "$GIGPO_WORKSPACE/online-run" --baseline-groups 1 --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

Use a new output directory for each run. Each baseline group contains 8 episodes. A baseline with no successes returns `BLOCKED_MODEL_CAPABILITY`; otherwise each training group is freshly sampled after weight synchronization, followed by same-seed evaluation. The CLI accepts 1–16 baseline groups, 0–20 updates and 1–50 turns. `--updates 0` performs a CPU capability baseline; it still loads the model and runs the environment.

`--precision bf16` uses BF16 compute with FP32 master parameters and gradient reduction; `--precision fp32` uses FP32 throughout. The Actor and rollout use RLinf's native attention resolver (SDPA in the retained environment). Full-sequence training and cached generation can differ numerically; inspect the saved logprob diagnostics.

For the native GRPO comparison, retain the same assets, seed, precision and update count on one GPU:

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/grpo_comparison.yaml --output "$GIGPO_WORKSPACE/grpo-run" --baseline-groups 1 --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

The [comparison overlay](configs/grpo_comparison.yaml) selects `grpo_dynamic` with `advantage_mode: trajectory`, retaining rollout, optimizer and loss settings. Both estimators use the same invalid-action cost; GiGPO also computes step and Anchor credit. `GIGPO_ESTIMATOR=grpo` with the online config selects the same native estimator.

## 5. Inspect outputs and checkpoints

The `online_alfworld` measurement harness writes `resolved_config.yaml`, `summary.json`, raw trajectories, Actor batches and manifests. The native Runner outputs are described in section 4. Inspect the following before accepting a run:

| Output | What to check |
|---|---|
| Run status and baseline/post-evaluation wins | Gate outcome and measured task successes |
| `effective_updates`, gradients and parameter deltas | Actual nonzero optimization steps |
| Policy versions and synchronization diagnostics | Rollout and Actor weight agreement |
| Logprob error diagnostics | Sampled-policy versus Actor probabilities |
| Source hashes and resolved config | Reproduction inputs |

To export final model and optimizer state, set `gigpo.save_final_checkpoint: true` in your YAML before launch; its default is `false`. The run saves native FSDP checkpoint artifacts under `output/checkpoint`, including `model_state_dict/full_weights.pt` and `dcp_checkpoint/`, and records the path and policy version in the summary. The CLI exposes no resume option; this flag exports checkpoint evidence.

The producer declares episode membership and caps before collection. Anchor identity uses raw pre-action observations. `rewards` repeats episode returns; `step_rewards` preserves `10 × won`, with invalid-action costs recorded separately. Masks exclude prompt and padding tokens; response token `j` uses logits at `j-1`. Manifest v1 requires natural terminal episodes; v2 accepts complete bounded prefixes with declared caps. Codes 1, 2 and 3 mean observed success, independently observed failure and a complete capped prefix. Environment termination, truncation and model EOS remain separate.

## Reuse and replay

Reuse an initial baseline while collecting fresh training groups:

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/online_alfworld.yaml --output "$GIGPO_WORKSPACE/online-reuse" --baseline-groups 1 --baseline-artifact "$GIGPO_WORKSPACE/online-run/baseline-0" --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

Supply one distinct version-0 artifact per baseline group. Multiple paths follow the same option. Checkpoint path, mode, precision and attention backend must match; legacy artifacts without backend metadata use eager. For an optimizer replay check, replace `--baseline-artifact` with `--replay-artifact` and keep `--updates 1`; supply one distinct artifact per rollout group. Replay loads tensor-only PyTorch payloads with `weights_only=True` and rejects executable pickle objects. Replay and baseline reuse are mutually exclusive. Replay returns `REPLAY_VALIDATION_PASS` and `fresh_online_learning: false`.

## Troubleshooting

| Symptom | Action |
|---|---|
| Import failure or missing `alfworld-download` | Activate the intended environment; install runtime extras there. A base shared via `.pth` may expose packages without their executable scripts. Reuse downloaded assets or restore the script with a proper installation in the writable environment. |
| Core revision or asset check fails | Check `RLINF_EXPECTED_ROOT`, `GIGPO_REFERENCE_ROOT`, checkpoint revision and `GIGPO_GAMEFILE`. |
| `BLOCKED_MODEL_CAPABILITY` | Inspect baseline trajectories and wins; verify the selected task and checkpoint before increasing the bounded baseline count. |
| Existing output directory | Select a fresh output path; preserve the previous evidence. |
| Replay/manifest rejection | Match policy metadata and complete group membership; preserve termination and cap records. |
| CUDA memory failure or worker failure | Retain logs and summary, verify the allocation and fixed batch settings, then rerun in a new output directory after correcting the cause. |

## Verification

CPU verification instructions are in [README.md](README.md). After the environment and reference setup above, run the complete CPU suite from the Hub root:

```bash
python -m pip freeze > "$GIGPO_WORKSPACE/dependencies-before-tests.txt"
python -m pip install --dry-run -r algorithms/gigpo/requirements-test.txt
```

Inspect this test-dependency dry-run plan. If it would replace an existing Torch build, resolve the conflict first. Once compatible, install and test:

```bash
python -m pip install -r algorithms/gigpo/requirements-test.txt
GIGPO_REQUIRE_REFERENCE_PARITY=1 python -m pytest -q algorithms/gigpo/tests algorithms/gigpo/integration_tests
python .agents/skills/route.py check
```

pytest should exit without failures and execute the required reference checks. Review skips separately. The route check should also exit successfully.

The default recorded ALFWorld fixture contains four successes from the original environment with scripted actions; it supplies deterministic adapter tests, not a learned-policy result. The production-configuration test loads the shipped YAML with temporary asset paths and checks configuration contracts without loading a model. Inspect skips separately from passes; source parity verifies the pinned reference revision and hash.

To check your own deployment artifacts, optionally set `GIGPO_SUCCESS_ARTIFACT` to a four-success directory containing `summary.json` and `trajectories.jsonl`, and `GIGPO_PRODUCTION_CONFIG` to its production `resolved_config.yaml`, then rerun the same command.

## Recorded results

The current single-GPU native candidate passed a two-update A40 smoke with Qwen2.5-1.5B-Instruct, FP32/SDPA, 32 episodes per group and a 20-turn cap. Step 0 had 8 natural wins and 24 cap truncations; step 1 had 4 wins and 28 truncations. Both steps had finite nonzero GiGPO advantages and gradients, changed parameters and exact 339-tensor weight synchronization. Maximum behavior/Actor logprob errors were `0.00007820` and `0.00006151`, below `0.0002`. Normal Runner exit, worker cleanup and two-cycle GPU release/reinitialization passed. These results verify the engineering path; the two groups do not establish a learning improvement.

The following table belongs to an earlier frozen runtime, including its separate dual-GPU implementation. Those measurements do not establish support in this candidate.

The WP2 acceptance baseline passed 181 CPU and real-artifact tests with zero skips. The frozen runtime at `9aabe516a04aec99f52c7cc80d3f0000cdc0d13b` also completed these bounded free-form runs with Qwen2.5-1.5B-Instruct:

| Run | Observed result |
|---|---|
| Single GPU, BF16, ten fresh updates | 10/10 effective updates; policy version 10; exact synchronization of 339 tensors; max/mean logprob error 0.684973240/0.023720798; wins 3/8 before and 2/8 after |
| Dual GPU, BF16, fresh update | Both ranks had nonzero gradients and parameter changes; exact synchronization; max logprob error 0.599838495/0.441101074; wins 4/16 before and after |
| BF16 GiGPO/native GRPO replay control | Byte-identical Actor input and identical full logprob diagnostics: max 0.476049900, mean 0.023549408 across 33,919 valid tokens |
| Native HF/FSDP BF16 diagnostic | Identical full forwards with SDPA; cache/full max errors 0.128802/0.143326, compared with native normalization errors 0.132294/0.144482 |

The retained A800 single-GPU FP32 run measured gradient norm 7.8687615, maximum parameter change 9.23872e-7 and exact synchronization of 339 tensors, with 3/16 wins before and after. Its incomplete Hub fingerprint prevents attribution to the frozen runtime above. These are bounded engineering results; no task-success improvement or paper-level benchmark result was established.

BF16 cache decoding and full-sequence training differ numerically even with matching weights and dtypes. The native GRPO control shares this integration's rollout/Actor infrastructure; it is not an independent upstream end-to-end reproduction. The measured ten-update maximum is an observation, not a general acceptance threshold. Preserve full token diagnostics and validate new checkpoints and hardware separately.
