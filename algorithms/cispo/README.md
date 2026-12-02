# CISPO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

Clipped IS-weight Policy Optimization (CISPO) adds a token-level policy loss to RLinf’s math reasoning trainer. Each generated token’s weight is its current probability divided by its old probability, clipped to the configured bounds. CISPO holds that weight fixed while differentiating the token’s log probability, so a clipped token with a nonzero GRPO advantage still contributes a gradient. [MiniMax-M1, §3.1](https://arxiv.org/html/2506.13585v1#S3.S1)

The [eight-batch configuration](configs/cispo-math-fsdp.yaml) targets one BF16-capable NVIDIA GPU with an FSDP actor and vLLM rollout. It sets `adv_type=grpo` and `loss_type=cispo`, averages over generated tokens, and uses RLinf’s math reward. The example sets `clip_ratio_low=1.0` and `clip_ratio_high=0.2` for a weight range of [0, 1.2]. The training configuration uses [RLinf ee2cab65](https://github.com/RLinf/RLinf/tree/ee2cab65adfc836305b258da44fab2679179e1ae).

## Install

From the RLinf-Hub root, set the project and framework paths. For an existing RLinf checkout, set `RLINF_PATH` to its absolute path.

```bash
export CISPO_DIR="$PWD/algorithms/cispo"
export RLINF_PATH="$(dirname "$PWD")/RLinf"
```

For a new installation, clone RLinf at the tested revision and install its CUDA 12.4 environment with vLLM 0.8.5. This recipe uses PyTorch 2.6.0 and Transformers 4.51.1.

```bash
git clone https://github.com/RLinf/RLinf.git "$RLINF_PATH"
git -C "$RLINF_PATH" checkout ee2cab65adfc836305b258da44fab2679179e1ae
(cd "$RLINF_PATH" && UV_TORCH_BACKEND=cu124 bash requirements/install.sh agentic \
  --engine vllm --vllm 0.8.5 --python 3.11.9 --no-apex)
```

Activate the agentic environment and export the extension before starting Ray. CISPO uses RLinf’s existing dependencies.

```bash
source "$RLINF_PATH/.venv/bin/activate"
export PYTHONPATH="$CISPO_DIR:$RLINF_PATH${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=cispo
```

## Verification

Run the five offline CPU tests in the activated environment. They check RLinf’s loss dispatch, clipping, gradients, response masks, an optimizer step using GRPO advantages, and Hydra configuration.

```bash
python -m pytest -q "$CISPO_DIR/tests"
```

With PyTorch 2.8.0 on CPU, pytest reported `5 passed` on both the pinned revision and [RLinf 28dea4ba](https://github.com/RLinf/RLinf/tree/28dea4ba95a40111eb9e2c227d86fb63d329d083). In a separate local Ray run, an RLinf worker loaded CISPO and updated a two-output linear policy. Its weight gradient had L2 norm 0.50 and the SGD step changed the weights by 0.05 in L2 norm.

## Run math training

Download the pinned checkpoint and JSONL file into a fresh run directory. The recipe uses the first 128 examples before filtering by prompt length. [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) · [AReaL-boba](https://huggingface.co/datasets/inclusionAI/AReaL-boba-Data)

```bash
export CISPO_RUN_DIR="$(mktemp -d "$PWD/../cispo-run.XXXXXX")"
hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --revision ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562 --local-dir "$CISPO_RUN_DIR/model"
hf download --repo-type dataset inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl \
  --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 --local-dir "$CISPO_RUN_DIR/data"
head -n 128 "$CISPO_RUN_DIR/data/AReaL-boba-106k.jsonl" > "$CISPO_RUN_DIR/data/boba-first128.jsonl"
```

The run uses eight rollout batches on one GPU. Each batch contains two prompts of up to 512 tokens, with four replies of up to 3,584 new tokens per prompt. The actor takes four optimizer steps per batch. Each step averages the loss over the generated tokens in two replies. On a shared node, set RLinf’s component placement to your allocated GPU.

```bash
python "$RLINF_PATH/examples/reasoning/main_grpo.py" \
  --config-path "$CISPO_DIR/configs" --config-name cispo-math-fsdp \
  "actor.model.model_path='$CISPO_RUN_DIR/model'" \
  "data.train_data_paths=['$CISPO_RUN_DIR/data/boba-first128.jsonl']" \
  "runner.output_dir='$CISPO_RUN_DIR/results'"
```

RLinf writes the driver log to `$CISPO_RUN_DIR/results/cispo-math/log/main.log`. Check for the checkpoint at `checkpoints/global_step_8/actor` under the same experiment directory. In TensorBoard, check that `actor/training/actor/policy_loss` is finite. A positive, finite `actor/training/actor/grad_norm` indicates a learning signal. Groups with identical rewards have zero GRPO advantages.

On one 48 GB NVIDIA A40, the example completed eight rollout batches in 10 minutes 31 seconds. The step-8 checkpoint recorded 32 Adam updates. Compared with the initial checkpoint, the first attention layer’s query projection changed by 0.01803 in L2 norm, and its largest Adam second moment was 2.58 × 10⁻⁸.

RLinf writes the final checkpoint before reporting the last batch to TensorBoard. Of the 28 minibatches logged, four had positive gradient norms, with a maximum of 1.5308. All logged policy losses were finite.
