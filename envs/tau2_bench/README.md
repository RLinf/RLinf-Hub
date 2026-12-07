# τ²-bench Retail

[English](README.md) | [简体中文](README.zh-CN.md)

This package connects the [τ²-bench](https://github.com/sierra-research/tau2-bench)
Retail environment to RLinf as a White-Box Agent. It runs multi-turn rollout and
synchronous trajectory-level GRPO training, in English and Chinese.

It covers text Retail tasks only, with at most one tool call per assistant turn.
Voice mode and the other τ²-bench domains are out of scope.

Each episode gets its own copy of the Retail database and is scored by τ²-bench
when it ends. The tests target RLinf commit
`28dea4ba95a40111eb9e2c227d86fb63d329d083`.

## How it works

```mermaid
flowchart LR
    Loop["RetailAgentLoopWorker (prompt cache · user-turn trim)"]
    Parser["White-Box Parser (retail-json)"]
    Rollout["SGLangWorker (TP=1 / TP=2 · RadixCache)"]
    Tool["RetailToolWorker (per-session lock · isolated Retail DB)"]
    Eval["τ²-bench Evaluator (EN / ZH rewards)"]
    Actor["MAFSDPActor (trajectory GRPO · assistant-only mask)"]

    Loop -->|"prompt_ids"| Rollout
    Rollout -->|"output_ids"| Parser
    Parser -->|"ToolChannelRequest"| Tool
    Tool -->|"tool and customer messages"| Loop
    Tool -->|"final trajectory"| Eval
    Eval -->|"episode rewards"| Loop
    Loop -->|"DynamicRolloutResult"| Actor
    Actor -.->|"sync BF16 weights"| Rollout
```

The AgentLoop sends each assistant action to an isolated Retail session. Tool
results and customer messages come back as context for the next turn. Only the
tokens the assistant generates are used to train the actor.

## Installation

Start from a Python 3.12 RLinf agentic environment built from the
[RLinf installation guide](https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html)
at commit `28dea4ba95a40111eb9e2c227d86fb63d329d083`. Then, from the Hub root in
Bash, install the pinned τ²-bench package and set the module and data paths:

```bash
export GIT_LFS_SKIP_SMUDGE=1
python -m pip install --src "$PWD/.retail-src" -r envs/tau2_bench/requirements.txt
export TAU2_DATA_DIR="$PWD/.retail-src/tau2/data"
export PYTHONPATH="$PWD/envs/tau2_bench${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=tau2_retail
export LITELLM_LOCAL_MODEL_COST_MAP=True
```

`tau2_retail.register()` adds `SupportedModel("llama")` and the `retail-json`
White-Box tool-call parser (`@register_toolcall_parser("retail-json")`). It runs
in every driver and Ray worker process.

`LITELLM_LOCAL_MODEL_COST_MAP=True` tells LiteLLM to use the pricing table
shipped with the package instead of fetching one at startup. Calls to the
customer and judge still need network access to the provider.

### 1. Get a checkpoint

Rollout and training both need a local checkpoint. Request access to
[`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/tree/0cb88a4f764b7a12671c53f0838cd831a0843b95)
on the model page, then log in with a Hugging Face token and download the pinned
3B BF16 weights:

```bash
export RETAIL_MODEL_PATH="$HOME/.cache/rlinf/retail/Llama-3.2-3B-Instruct"
hf auth login
hf download meta-llama/Llama-3.2-3B-Instruct \
  --revision 0cb88a4f764b7a12671c53f0838cd831a0843b95 \
  --local-dir "$RETAIL_MODEL_PATH"
```

Already have a compatible unquantized checkpoint? Point `RETAIL_MODEL_PATH` at
it and skip the download.

### 2. Set the API key

Live rollout and training call the simulated customer and judge through LiteLLM.
The example below uses OpenAI. For another provider, use its model identifier
and credentials.

```bash
export TAU2_USER_MODEL=openai/gpt-4o-mini
read -rsp 'OpenAI API key: ' OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
```

The offline CPU tests need neither weights nor an API key.

## Usage

List the task IDs available in English or Chinese:

```bash
python -m tau2_retail --language en
python -m tau2_retail --language zh
```

`RetailToolWorker` is configured in
[`configs/retail_worker.yaml`](configs/retail_worker.yaml) and registered through
`tool_worker_info()` with `has_session=True`. Every request in one episode must
carry the same `session_id` and `tool_name="tau2_retail"`. The AgentLoop waits up to
`agentloop.tool_request_timeout_s` seconds for a tool request (300 by default);
session cleanup waits at most 30 seconds.

| Request | Arguments | Result |
|---|---|---|
| `session_start` | `language`, `task_id`, `seed` | Policy prompt, tool schemas, and initial customer messages |
| `execute` | `assistant`: a τ²-bench text assistant message, with optional `tool_calls` | New tool or customer messages, `done`, and the terminal `reward` when the episode ends |
| `session_end` | none | Close the episode and release simulator state |

## Rollout

[`tau2_retail.rlinf_rollout`](tau2_retail/rlinf_rollout.py) runs the AgentLoop
through SGLang with the settings in
[`configs/retail_rollout.yaml`](configs/retail_rollout.yaml).

Start with the default single-GPU `TP=1` configuration:

```bash
python -m tau2_retail.rlinf_rollout
```

Check that the output JSON contains `rewards` and `termination_reason`. Override
`task.language` or `task.task_id` on the command line (for example
`task.task_id=34`). For `TP=2`, make two GPUs visible on the same node and run:

```bash
python -m tau2_retail.rlinf_rollout   rollout.tensor_parallel_size=2 rollout.enforce_eager=false
```

## Training

You need an unquantized local Llama 3.2 Instruct checkpoint in
`RETAIL_MODEL_PATH`. Training runs a synchronous FSDP actor with SGLang rollout
and trajectory-level GRPO. The recipe is in
[`configs/retail_train.yaml`](configs/retail_train.yaml), with
`tools.retail.max_inflight=8` by default.

The default placement puts the actor and rollout on the first visible GPU:

```bash
python -m tau2_retail.train
```

On a node with two visible GPUs, this puts them on devices `0-1`. If you use
`CUDA_VISIBLE_DEVICES` to limit visibility, that list has to contain two GPUs.

```bash
python -m tau2_retail.train 'cluster.component_placement={actor\,rollout\,reward:"0-1"}'
```

The default config runs at most two training steps and writes TensorBoard logs.
Only assistant response tokens carry `response_mask=True`; customer and tool
messages stay in the context and are not trained on.

## Verification and results

Run the offline CPU contract tests from the Hub repository root (no GPU, model
weights, or API key required):

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q envs/tau2_bench/tests
```

After setting `TAU2_DATA_DIR` and `RETAIL_MODEL_PATH`, run the single-GPU
functional acceptance script from the Hub repository root (tested on an 80 GB
A800; at least 32 GB VRAM recommended for collocated FP32 FSDP + SGLang; no API
key required):

```bash
bash envs/tau2_bench/reproduce/run_acceptance.sh
```

On A800, an environment with only FlashAttention 4 can make the pinned RLinf
actor select a CuTe kernel that fails during the FSDP forward pass. Use an
Ampere-compatible attention build, or a separate environment without an external
FlashAttention package so the actor selects PyTorch SDPA. This does not change
SGLang's Triton rollout backend.

If RLinf was installed from source with `--no-root`, keep `Megatron-LM` on
`PYTHONPATH` because `AgentRunner` imports `megatron.core` even in FSDP mode.
The script runs the offline CPU suite, then runs two single-GPU training steps
on task `en/34` with scripted actions and fixed customer replies, writing
`acceptance.json` (`"passed": true`), `cpu.log`, and `gpu.log` (pass an empty
directory argument to keep outputs in a chosen path).

| Check | Scope | Result |
|---|---|---|
| Offline CPU tests (`pytest`) | EN/ZH Retail rewards, tool parsing, trimming, worker concurrency, actor loss mask | 41/41 passed |
| Single-GPU training (`en/34`, 2 steps) | Scripted actions + fixed customer, original Retail evaluator, 1× A800-SXM4-80GB | `retail_reward_groups = [[1.0, 0.0], [1.0, 0.0]]` |
| FSDP Actor updates | Sampled first 16 rows of `model.layers.0.self_attn.q_proj.weight` (BF16) | Step 1: `grad_norm=53.43`, `9,531` changed; Step 2: `grad_norm=136.08`, `9,927` changed |
| SGLang weight sync readback | Read back after step 1 (`shape=[16, 3072]`) | `exact_bf16_match: true` |

Because tool actions are replayed and the customer is fixed, the acceptance
script verifies functional wiring, evaluator rewards, optimizer updates, and
Actor-to-SGLang weight sync rather than policy quality.
