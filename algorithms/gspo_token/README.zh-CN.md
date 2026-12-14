# RLinf 的 GSPO-token 策略损失

[English](README.md) | [简体中文](README.zh-CN.md)

[GSPO-token](https://arxiv.org/html/2507.18071v2#S4.SS3) 用整条回答的概率比率判断是否裁剪，同时支持为每个 token 分配不同的优势。这个扩展注册了 `gspo_token` 策略损失，附带 FSDP 和 SGLang 的单轮数学推理训练配置。验证版本为 [RLinf `b5527871`](https://github.com/RLinf/RLinf/tree/b5527871e8c46c2e1b8331d6aa2a7563f3bffe91)。

## 损失函数如何使用优势

先对有效 token 的新旧对数概率差取均值，再取指数，就得到整条回答共享的比率。论文第 4.3 节的停梯度操作保留了这个比率的数值，让每个 token 的梯度只经过自身的对数概率。以单条回答为例，比率为 1、优势为 `[1, -1]` 时，损失为零，对数概率的梯度却是 `[-0.5, 0.5]`。

[数学训练配置](configs/gspo-token-math-fsdp.yaml) 复用 RLinf 的 `adv_type: grpo` 和 `reward_type: math`。GRPO 给同一条回答的所有有效 token 分配相同的优势。掩码、裁剪区间和回答权重一致时，损失值和梯度都与基础 GSPO 相同。若要在回答内部区分各个 token 的贡献，需由上游提供逐 token 优势。

| 配置 | 要求                                                                                                                                |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------- |
| 输入 | `logprobs`、`old_logprobs` 和 `advantages` 均为 FP32，形状均为 `[batch, tokens]`。可用 `loss_mask` 指定有效位置。         |
| 聚合 | `loss_agg_func: seq-mean-token-mean` 让每条非空回答权重相同。整批都没有有效 token 时，损失为零，仍可反向传播。                    |
| 裁剪 | 使用 `clip_ratio_low: 0.0003` 和 `clip_ratio_high: 0.0004`。保留 `clip_ratio_c: null` 和 `importance_sampling_fix: false`。 |
| 微批 | 固定每个微批的样本数，设置 `enable_dynamic_batch_size: false` 和 `use_valid_token_scale: false`。                               |

## 安装

在 Linux x86-64 环境中，从 RLinf-Hub 根目录用 Bash 执行命令。准备好 Git、uv、C++ 编译工具和与 PyTorch 匹配的 CUDA 工具包。A800 实测环境使用 Python 3.10.12、PyTorch 2.8.0、CUDA 12.8、FlashAttention 2.8.3、SGLang 0.5.5、Transformers 4.57.1 和 Ray 2.60.1。

在 Hub 同级目录检出 RLinf，安装 `agentic` 依赖。[RLinf 安装脚本](https://github.com/RLinf/RLinf/blob/b5527871e8c46c2e1b8331d6aa2a7563f3bffe91/requirements/install.sh) 没有 SGLang 0.5.5 的预设组合，以下命令直接指定 FSDP 训练所用的依赖版本。

```bash
export RLINF_PATH="$(dirname "$PWD")/RLinf-b5527871"
git clone https://github.com/RLinf/RLinf.git "$RLINF_PATH"
git -C "$RLINF_PATH" checkout --detach b5527871e8c46c2e1b8331d6aa2a7563f3bffe91
uv venv --seed --python 3.10 "$RLINF_PATH/.venv"
source "$RLINF_PATH/.venv/bin/activate"
uv --no-config pip install -e "${RLINF_PATH}[agentic]" sglang==0.5.5 transformers==4.57.1 \
  torchvision==0.23.0 compressed-tensors==0.11.0 'cuda-python>=12.8,<13' \
  'setuptools<81' apache-tvm-ffi==0.1.9 packaging wheel
MAX_JOBS=2 uv --no-config pip install --no-build-isolation flash-attn==2.8.3
python -m pip install -r algorithms/gspo_token/requirements.txt
```

## 注册扩展与 CPU 测试

每次打开新终端后，在 Hub 根目录执行以下命令。驱动进程和 Ray worker 都需要访问这些路径。重复注册成功后，命令会正常退出。

```bash
export RLINF_PATH="$(dirname "$PWD")/RLinf-b5527871"
source "$RLINF_PATH/.venv/bin/activate"
export GSPO_DIR="$PWD/algorithms/gspo_token"
export PYTHONPATH="$GSPO_DIR:$RLINF_PATH${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=gspo_token
export GSPO_WORK="$(dirname "$PWD")/gspo-token-runs"
mkdir -p "$GSPO_WORK/data"
python -c 'import gspo_token; gspo_token.register(); gspo_token.register()'
```

无需下载模型即可运行离线测试。

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider algorithms/gspo_token/tests
```

实测 **97 项通过，6 项跳过**。设置 `GSPO_MODEL_PATH` 并启用 CUDA 后，即可运行这 6 项 GPU 测试。

## 准备八卡训练

下载 [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) 和 [AReaL-boba](https://huggingface.co/datasets/inclusionAI/AReaL-boba-Data)。Boba 自带提示标记，保留 `apply_chat_template: false` 即可。

```bash
export GSPO_MODEL_PATH="$GSPO_WORK/DeepSeek-R1-Distill-Qwen-1.5B"
hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --revision ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562 --local-dir "$GSPO_MODEL_PATH"
hf download inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl --repo-type dataset \
  --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 --local-dir "$GSPO_WORK/data"
```

[基础 YAML](configs/gspo-token-math-fsdp.yaml) 沿用早期启动检查的设置，默认采样 2 轮（rollout），每条序列最多 4,096 个 token。单张 A800 实测中，首轮 16 条回答全部触及 3,072 个 token 的生成上限，得到相同奖励。各组的 GRPO 优势均为零，因此首轮两次更新的梯度范数都为零。

为减少截断，两次八卡实验都将序列上限调至 18,432 个 token，每条回答最多可生成 17,408 个 token。训练采样参数保持 `temperature=1.0`、`top_p=1.0` 和 `top_k=1000000`。

<details>
<summary>对照 YAML 默认值与 200 轮训练参数</summary>

下方列出 `GSPO_RUN` 和 `GSPO_200` 通过 Hydra 修改的训练参数。注释标出合并上游配置后的原值，`added` 表示新增字段。按本文命令运行时，无需手动修改 YAML。

```yaml
runner:
  max_steps: 200                # was 2
  save_interval: 50             # was 1
  seq_length: 18432             # was 4096
algorithm:
  group_size: 8                 # was 4
data:
  rollout_batch_size: 16        # was 4
actor:
  fsdp_config:
    gradient_checkpointing: true  # was false
  optim:
    lr: 1.0e-6                  # was 2.0e-5
    weight_decay: 0.0           # was 0.05
    lr_scheduler: constant      # added
    lr_warmup_steps: 0          # added
    min_lr: 1.0e-6              # added
  lr_sched:
    max_lr: 1.0e-6              # was 2.0e-5
    min_lr: 1.0e-6              # was 0.0
    lr_warmup_fraction: 0.0     # was 0.01
```

提示长度上限 `data.max_prompt_length` 保持 1,024。RLinf 从 `runner.seq_length` 中减去这个值，得到 `algorithm.sampling_params.max_new_tokens`（3,072 → 17,408）。`actor.model.seq_length` 和 `actor.model.encoder_seq_length` 随序列上限同步变化。离线评测单独使用 LLMEvalKit 的 `--max_tokens_per_call 32768`。

</details>

先定义两次实验共用的 `GSPO_RUN`，再分别在训练和断点恢复命令里设置轮数与检查点保存间隔。`actor,rollout,reward: all` 会让三个组件共用所有可见的 GPU，请在独占节点上运行。

```bash
GSPO_RUN=(
  python "$RLINF_PATH/examples/reasoning/main_grpo.py"
  --config-path "$GSPO_DIR/configs" --config-name gspo-token-math-fsdp
  runner.seq_length=18432 actor.fsdp_config.gradient_checkpointing=true
  algorithm.loss_type=gspo_token algorithm.adv_type=grpo algorithm.kl_beta=0.0
  algorithm.group_size=8 data.rollout_batch_size=16 algorithm.n_minibatches=2
  algorithm.sampling_params.temperature=1.0 algorithm.sampling_params.top_p=1.0
  algorithm.sampling_params.top_k=1000000 algorithm.sampling_params.repetition_penalty=1.0
  actor.optim.lr=1.0e-6 actor.optim.weight_decay=0.0 +actor.optim.lr_scheduler=constant
  +actor.optim.lr_warmup_steps=0 +actor.optim.min_lr=1.0e-6
  actor.lr_sched.max_lr=1.0e-6 actor.lr_sched.min_lr=1.0e-6 actor.lr_sched.lr_warmup_fraction=0.0
)
```

训练前，在同一个终端按[准备训练集](REPRODUCE.zh-CN.md#准备训练集)一节设置 `GSPO_TRAIN_JSONL`，生成包含 89,797 条样本的 `train.jsonl`。

## GPU 与分布式验证

设置好模型路径后，在独占的八卡节点运行以下测试。Ray 按指定的 worker 数量启动进程，每个进程使用一张卡。FSDP 测试用小型分类策略调用 RLinf 的训练步骤。

```bash
(
  set -e
  python -m pytest -s -q -p no:cacheprovider algorithms/gspo_token/tests
  python algorithms/gspo_token/tests/ray_smoke.py --gpu --workers 1 2 8
  for n in 1 2 8; do
    python -m torch.distributed.run --standalone --nproc-per-node="$n" \
      algorithms/gspo_token/tests/fsdp_parity.py
  done
)
```

| 检查项                 | A800 80 GB 实测结果                                                                                                               |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| 启用 CUDA 后的完整测试 | 103 项通过。合成张量的 CPU 与 CUDA 对照覆盖最长 8,192 个位置。                                                                    |
| 真实模型与指定优势     | 优势 `[2, 1, -1, -2]` 对应的梯度为 `[-0.5, -0.25, 0.25, 0.5]`。翻转第二个优势的符号后，只有第二个位置的对数概率梯度发生变化。 |
| 同一回答内优势相同     | 对照基础 GSPO 公式，参数梯度和更新一次后的权重最大绝对误差均为 0。                                                                |
| Ray                    | 分别启动 1、2、8 个 worker，每个进程均成功加载扩展并通过前向和反向检查。                                                          |
| FSDP                   | 分别使用 1、2、8 张卡，每卡微批大小取 1、2、4，覆盖三种掩码。全部 27 种组合均通过 FP64 参考值校验。                               |

## 训练与断点恢复

两组实验都在单机 8 张 A800 80 GB 上运行，训练数据取自筛选后的 AReaL-boba。每轮采样 16 道题，每题生成 8 条回答，每条最多生成 17,408 个 token。

| 实验                                    | 实测结果                                                                                                                            |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| 从原始模型独立训练 200 轮               | 共生成 25,600 条回答，400 次更新的梯度范数均有限且非零。第 50、100、150、200 轮的检查点分别记录了 100、200、300、400 次优化器更新。 |
| [从第 10 轮恢复训练](REPRODUCE.zh-CN.md#训练与恢复) | 前 20 次更新的梯度范数均非零。另起进程恢复后，首批 16 道题与预期一致。339 个参数状态的 Adam 步数均从 20 增至 22。 |

在定义了 `GSPO_RUN` 并准备好训练集的终端中检查 200 轮训练的配置。请为 4 份检查点预留空间。

```bash
run200=$(mktemp -d "$GSPO_WORK/long-XXXXXX")
GSPO_200=("${GSPO_RUN[@]}" "runner.output_dir=$run200"
  runner.max_steps=200 runner.save_interval=50 runner.resume_dir=null)
"${GSPO_200[@]}" --cfg job --resolve
```

确认输出包含 `loss_type: gspo_token`、`seq_length: 18432` 和 `max_new_tokens: 17408`，再在同一终端启动训练。

```bash
"${GSPO_200[@]}"
```

训练结束后，确认 `$run200/gspo-token-math-fsdp/checkpoints/global_step_200` 下有 `actor/` 目录和 `data/data.pt` 文件。

![200 轮训练的平均奖励、平均回答长度，以及每轮两个小批次各自的梯度范数和裁剪比例](assets/training-curves.png)

浅色线表示每轮实测值，深色线从第 10 轮开始显示最近 10 轮的均值。上排两图分别统计每轮 128 条回答的平均奖励和平均长度。答对得 +5 分，其余情况得 −5 分。

这次 200 轮训练中，每轮第一个小批次的 `actor/ratio` 均为 1，`actor/clip_fraction` 均为 0%。第二个小批次的平均裁剪比例为 12.19%。RLinf 按有效 token 数对这两个指标加权。

训练进程在写入最后一轮指标前就返回了，因此原始 TensorBoard 日志只记录了 398 次更新。上图用驱动进程记录的全部 400 次更新在 TensorBoard 中绘制。两份记录中重叠的 5,771 个标量均在容差范围内一致。

## 数学基准评测结果

对比了原始 DeepSeek-R1-Distill-Qwen-1.5B 和第 200 轮导出的 BF16 权重。两者都使用 [LLMEvalKit `c0148580`](https://github.com/RLinf/LLMEvalKit/tree/c0148580dbe46bc7dc82bef57e4f3f3062ead17e)、vLLM 0.11.0 和 `r1-distilled-qwen` 提示模板。随机种子为 0，采样温度为 0.6，`top_p=0.95`，每条回答最多生成 32,768 个 token。

Avg@k 表示每题采样 k 次后，所有回答中正确答案所占的比例。下表保留判分器的原始结果，达到长度上限的回答也计入总数。

| 数据集                                                                                                                          | 硬件      | 指标   |              原始模型 |             第 200 轮 |
| ------------------------------------------------------------------------------------------------------------------------------- | --------- | ------ | --------------------: | --------------------: |
| [AIME 2024](https://github.com/RLinf/LLMEvalKit/blob/c0148580dbe46bc7dc82bef57e4f3f3062ead17e/evaluation/data/aime24/test.jsonl) | 8 × A800 | Avg@32 |     29.17%（280/960） |     29.17%（280/960） |
| [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be)                 | 8 × A100 | Avg@8  | 83.75%（3,350/4,000） | 84.55%（3,382/4,000） |
