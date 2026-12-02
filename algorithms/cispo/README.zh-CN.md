# 在 RLinf 中使用 CISPO

[English](README.md) | [简体中文](README.zh-CN.md)

Clipped IS-weight Policy Optimization（CISPO）为 RLinf 的数学推理训练提供 token 级策略损失。训练沿用 GRPO 的组内优势，每个生成 token 的权重取其当前策略概率除以旧策略概率，再按上下限裁剪。裁剪后的权重不参与求导，因此概率比越界时，优势非零的 token 仍能通过自身的对数概率贡献梯度。[MiniMax-M1 论文第 3.1 节](https://arxiv.org/html/2506.13585v1#S3.S1)

短测配置面向单张支持 BF16 的 NVIDIA GPU，使用 FSDP actor 和 vLLM rollout。配置选用 `adv_type=grpo` 和 `loss_type=cispo`，按生成 token 取平均，用 RLinf 的数学奖励函数打分。示例取 `clip_ratio_low=1.0` 和 `clip_ratio_high=0.2`，权重范围为 0 到 1.2。[八批次训练配置](configs/cispo-math-fsdp.yaml) · [训练使用的 RLinf 版本 ee2cab65](https://github.com/RLinf/RLinf/tree/ee2cab65adfc836305b258da44fab2679179e1ae)

## 安装

在 RLinf-Hub 根目录设置项目和框架路径。已有 RLinf 源码时，将 `RLINF_PATH` 设为该目录的绝对路径。

```bash
export CISPO_DIR="$PWD/algorithms/cispo"
export RLINF_PATH="$(dirname "$PWD")/RLinf"
```

首次安装时，下载指定版本的 RLinf 并安装 CUDA 12.4 训练环境。该配方使用 vLLM 0.8.5、PyTorch 2.6.0 和 Transformers 4.51.1。

```bash
git clone https://github.com/RLinf/RLinf.git "$RLINF_PATH"
git -C "$RLINF_PATH" checkout ee2cab65adfc836305b258da44fab2679179e1ae
(cd "$RLINF_PATH" && UV_TORCH_BACKEND=cu124 bash requirements/install.sh agentic \
  --engine vllm --vllm 0.8.5 --python 3.11.9 --no-apex)
```

激活训练环境，在启动 Ray 之前导出以下变量，让每个 worker 都能导入扩展。CISPO 的依赖已包含在 RLinf 环境中。

```bash
source "$RLINF_PATH/.venv/bin/activate"
export PYTHONPATH="$CISPO_DIR:$RLINF_PATH${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=cispo
```

## 验证

在已激活的环境中运行五项离线 CPU 测试，检查 RLinf 的损失分派、权重裁剪、梯度、回答掩码、使用 GRPO 优势的一次参数更新，以及 Hydra 配置。

```bash
python -m pytest -q "$CISPO_DIR/tests"
```

在 PyTorch 2.8.0 CPU 环境中，上述固定版本和 [RLinf 28dea4ba](https://github.com/RLinf/RLinf/tree/28dea4ba95a40111eb9e2c227d86fb63d329d083) 的 pytest 结果均为 `5 passed`。另一次本地 Ray 验证中，RLinf worker 自动加载 CISPO，并更新了一个有两个输出的线性策略。权重梯度的 L2 范数为 0.50，SGD 更新前后权重差的 L2 范数为 0.05。

## 运行数学推理训练

新建运行目录，下载固定版本的模型和 JSONL 数据。配方读取前 128 条样本，再按提示长度筛选。[DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) · [AReaL-boba](https://huggingface.co/datasets/inclusionAI/AReaL-boba-Data)

```bash
export CISPO_RUN_DIR="$(mktemp -d "$PWD/../cispo-run.XXXXXX")"
hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --revision ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562 --local-dir "$CISPO_RUN_DIR/model"
hf download --repo-type dataset inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl \
  --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 --local-dir "$CISPO_RUN_DIR/data"
head -n 128 "$CISPO_RUN_DIR/data/AReaL-boba-106k.jsonl" > "$CISPO_RUN_DIR/data/boba-first128.jsonl"
```

单卡训练共运行八个 rollout 批次。每批抽取两道题，每道题的提示最多 512 个 token，每题生成四个回答，每个回答最多生成 3584 个 token。每批做四次参数更新，每次在两个回答的有效 token 上计算平均损失。使用共享节点时，请将 RLinf 的组件放置在分配给你的 GPU 上。

```bash
python "$RLINF_PATH/examples/reasoning/main_grpo.py" \
  --config-path "$CISPO_DIR/configs" --config-name cispo-math-fsdp \
  "actor.model.model_path='$CISPO_RUN_DIR/model'" \
  "data.train_data_paths=['$CISPO_RUN_DIR/data/boba-first128.jsonl']" \
  "runner.output_dir='$CISPO_RUN_DIR/results'"
```

主进程日志保存在 `$CISPO_RUN_DIR/results/cispo-math/log/main.log`。确认同一实验目录下生成了 `checkpoints/global_step_8/actor`。在 TensorBoard 中检查 `actor/training/actor/policy_loss` 是否为有限值。若 `actor/training/actor/grad_norm` 为有限正数，说明该次更新收到了梯度信号。同一道题的回答若得分相同，组内 GRPO 优势均为零。

在一张 48 GB 的 NVIDIA A40 上，这个示例用时 10 分 31 秒，完成了八个 rollout 批次。第 8 批的检查点记录了 32 次 Adam 更新。与初始权重相比，第一层注意力的查询投影权重变化量的 L2 范数为 0.01803，该参数的 Adam 二阶矩最大值为 2.58 × 10⁻⁸。

RLinf 在将最后一批指标写入 TensorBoard 之前保存检查点并结束训练。已记录的 28 个 minibatch 中，4 个的梯度范数大于零，最大值为 1.5308。所有已记录的策略损失均为有限值。
