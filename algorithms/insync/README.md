# InSync Embodied Planner for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

Train the Qwen3.5-4B planner of [InSync](https://arxiv.org/abs/2612.04415) on EB-ALFRED with single-turn GRPO, using RLinf's VQA path with an FSDP2 actor and SGLang rollout. The reward comes from InSync's environment pool: it executes the generated plan in AI2-THOR and returns `R = S - λV`, task success minus λ times the inconsistencies flagged by its world-state verifier. Moved here from [RLinf#2034](https://github.com/RLinf/RLinf/pull/2034).

In single-turn mode the planner writes one complete plan for one rendered state and receives one reward, the same shape as visual question answering. InSync's paper trains multi-turn, with replanning after execution feedback and a turn-level advantage, so results of this recipe are not comparable to the paper's.

## Supported Scope

- **RLinf version:** `main` (`2596b45`), agentic install (SGLang 0.5.12.post1, transformers 5.6.1).
- **Upstream:** [InSync](https://github.com/InSync-robotics/InSync) environment pool (`insync_eb.pool`), SFT planner `insync-robotics/ebalfred-qwen35-sft`, RL data `insync-robotics/ebalfred-insync-data`.
- **Capabilities:** the `insync` reward, which sends each response to the pool's `/score`; the `insync` VLM dataset, which renders prompts with `data.apply_chat_template_kwargs` (the planner was fine-tuned with thinking off); a script that renders buffer states into training parquet; and a single-node recipe composed on RLinf's `vqa/qwen3-vl-2b-grpo-fsdp-geo3k` config.
- **Limitations:** single-turn only. Sequence packing is off because FSDP packing leaks Qwen3.5 Gated DeltaNet state across sequences ([RLinf#2045](https://github.com/RLinf/RLinf/issues/2045)). Validation is off because it would score through the same pool.

## Directory Layout

```text
algorithms/insync/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── qwen3.5-4b-grpo-fsdp-insync.yaml
├── insync/
│   ├── __init__.py        # register(): reward and dataset
│   ├── reward.py          # InsyncReward
│   └── dataset.py         # InsyncPlannerDataset
├── scripts/
│   └── prepare_data.py    # render buffer states into parquet (runs in InSync's embench)
└── tests/
    └── test_insync.py
```

## Install

From an RLinf checkout, install the agentic stack. It provides everything the extension imports, so `requirements.txt` needs no `pip install`; it records the tested RLinf commit.

```bash
bash requirements/install.sh agentic --no-apex && source .venv/bin/activate
export RLINF_PATH=$PWD
```

From the RLinf-Hub root, export the extension:

```bash
export INSYNC_DIR="$PWD/algorithms/insync"
export PYTHONPATH="$INSYNC_DIR:$RLINF_PATH${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=insync
```

## Usage

In RLinf's environment, download InSync's SFT planner and RL data:

```bash
hf download insync-robotics/ebalfred-qwen35-sft --local-dir $RLINF_PATH/ebalfred-qwen35-sft
hf download insync-robotics/ebalfred-insync-data --repo-type dataset --local-dir $RLINF_PATH/ebalfred-insync-data
```

The pool runs in InSync's `embench` environment and needs only CPUs and an X server. Set that environment up with the Setup section of [InSync's EmbodiedBench README](https://github.com/InSync-robotics/InSync/tree/main/embodiedbench) and the Data section of its [TRAINING.md](https://github.com/InSync-robotics/InSync/blob/main/embodiedbench/TRAINING.md). Then open a shell in that environment, change to InSync's `embodiedbench/` directory, and set the paths (replace the placeholders with your checkouts):

```bash
export PYTHONPATH=. EB_ROOT=/path/to/EmbodiedBench
export D=/path/to/RLinf/ebalfred-insync-data INSYNC_DIR=/path/to/RLinf-Hub/algorithms/insync
```

Start the pool and keep it running: it renders the start frames now and scores the plans during training. `--lam` is λ in `R = S - λV`, and `--workers` is the number of AI2-THOR simulators:

```bash
DISPLAY=:1 python -m insync_eb.pool --buffer $D/buffer.jsonl --frames ./frames \
    --workers 16 --session-workers 0 --displays 1.0 --lam 0.5 --port 18765
```

The simulators take a while to start. In a second shell with the same environment, directory, and exports, wait until the pool answers:

```bash
curl -s localhost:18765/health
```

Then render the start frames into the parquet layout of RLinf's VLM dataset; `--start` and `--count` select a range of buffer states. Each row holds `prompt` (`<image>` plus EmbodiedBench's planner prompt), `images` (the start frame as the JPEG bytes the pool saved), and `answer` (the buffer state index the reward sends to `/score`). The script stops without writing if more than 5% of the states get no frame:

```bash
python $INSYNC_DIR/scripts/prepare_data.py --buffer $D/buffer.jsonl --out /path/to/RLinf/insync_train.parquet
```

Back in RLinf's environment with the extension exported, launch single-node training (rollout, actor, and reward collocated on all GPUs):

```bash
python "$RLINF_PATH/examples/reasoning/main_grpo.py" \
  --config-path "$INSYNC_DIR/configs" --config-name qwen3.5-4b-grpo-fsdp-insync \
  rollout.model.model_path=$RLINF_PATH/ebalfred-qwen35-sft \
  data.train_data_paths="[\"$RLINF_PATH/insync_train.parquet\"]"
```

The recipe inherits RLinf's `vqa/qwen3-vl-2b-grpo-fsdp-geo3k` config. Its main overrides:

| Key | Value | Purpose |
|---|---|---|
| `reward.reward_type` | `insync` | The reward that `register()` adds. |
| `reward.pool_url` / `reward.max_workers` | `http://localhost:18765` / `64` | Pool address and concurrent `/score` requests. A failed request is retried with back-off (`reward.retries`, default 8; `reward.timeout`, default 1800 s); if any request still fails after its retries, the step stops with an error, because 0 is also a real reward. |
| `data.dataset_name` | `insync` | RLinf's base VLM dataset that also passes `data.apply_chat_template_kwargs` to the chat template. |
| `data.apply_chat_template_kwargs.enable_thinking` | `False` | The SFT planner was trained with thinking off. |
| `data.rollout_batch_size` | `8` | Prompts per step; with the base `algorithm.group_size: 8`, each step sends 64 plans to the pool. |
| `data.max_prompt_length` / `runner.seq_length` | `6144` / `7424` | The frame and planner prompt reach about 5.4k tokens; InSync's responses are up to 1280 tokens. |
| `data.val_data_paths` / `runner.val_check_interval` | `null` / `-1` | No validation set. |
| `runner.enable_dynamic_batch_size` / `actor.model.variable_seq_lengths` | `False` / `False` | Sequence packing off ([RLinf#2045](https://github.com/RLinf/RLinf/issues/2045)). |
| `actor.fsdp_config.use_liger_kernel` | `False` | Liger kernels do not cover Qwen3.5. |

Each step sends `rollout_batch_size × group_size` plans to the pool; scale `--workers` with it. Training runs much faster with `uv pip install flash-linear-attention`, which provides kernels for Qwen3.5's linear-attention layers.

## Multi-turn (Draft)

`insync/agent_loop.py`, `insync/advantage.py`, `insync/train_multiturn.py` and `configs/qwen3.5-4b-grpo-fsdp-insync-mt.yaml` are InSync's multi-turn loop and its turn-level advantage `insync_turn`, moved from [RLinf#2050](https://github.com/RLinf/RLinf/pull/2050). They do not run on RLinf `main` yet: the loop gives each planner turn its own image row through `AgentLoopOutput.multi_modal_inputs` and `generate(image_data=...)`, the interfaces of [RLinf#1891](https://github.com/RLinf/RLinf/pull/1891) before it merged, and #1891 landed on the Session Server path instead. Two pieces remain before multi-turn is usable:

- Move the loop onto RLinf's Session Server multimodal path.
- Land the padding fix in RLinf core: when a batch carries images, rows added to align data-parallel ranks must copy an image row's inputs with zero loss, otherwise a rank skips the vision tower and FSDP deadlocks.

`insync_turn` itself runs on `main`; its tests pass.

## Verification and Results

Run the offline CPU tests from the RLinf-Hub root, with `RLINF_PATH` exported as in Install:

```bash
PYTHONPATH="$PWD/algorithms/insync:$RLINF_PATH" python -m pytest -q algorithms/insync/tests
```

They check the reward against a fake pool (a direct score, a retry after a pool error or a 503, an error when retries run out, the pool is unreachable, or it answers with a non-2xx status, a payload without a numeric reward, or a reward that is not a finite float), the rejection of invalid reward settings and of answers that are not one non-negative state index per completion, registration through `RLINF_EXT_MODULE` and a repeated `register()`, that the dataset passes `apply_chat_template_kwargs` to the chat template and rejects kwargs it cannot pass, that `prepare_data.py` counts failed or non-image frames toward its 5% limit, and that the recipe composes on RLinf's config tree. Result on RLinf `2596b45` with CPU PyTorch: `38 passed`.

Training results from RLinf#2034, not re-run for this move: 10 steps on 4 × AMD Instinct MI325X (ROCm 7.0) from the SFT checkpoint, 8 prompts × 8 samples per step, on RLinf `836948e4`. All 640 samples were scored with no pool error, 99.8% parsed as plans, the verifier penalized 218, and 54 of 80 groups had non-identical rewards. Each step draws new buffer states, so the step mean follows the batch's difficulty; 10 steps check the pipeline and show no learning trend.

| Step | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean reward | 0.45 | 0.31 | −0.08 | −0.13 | −0.14 | 0.36 | 0.13 | 0.54 | 0.63 | 0.74 |

That run had sequence packing on, which biases the recomputed log-probabilities of every sequence that is not first in its micro-batch ([RLinf#2045](https://github.com/RLinf/RLinf/issues/2045); rewards are unaffected), and scored a failed pool request as 0. The recipe here turns packing off and fails the step when a request runs out of retries; this configuration has not been run on GPUs.
