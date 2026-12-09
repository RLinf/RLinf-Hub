# RLinf 上的 Flow Policy Optimization

[English](README.md) | [简体中文](README.zh-CN.md)

这个配方在 RLinf 的 MuJoCo-Warp HalfCheetah 上从头训练流策略。策略每步读取 17 个状态量，输出 6 个有界的关节控制量。训练使用 FSDP actor、Hugging Face rollout worker 和 GAE，适配版本为 [RLinf 提交 28dea4ba](https://github.com/RLinf/RLinf/commit/28dea4ba95a40111eb9e2c227d86fb63d329d083)。

FPO 用新旧策略给同一动作打分，两次计算共用噪声和流时间。对每组噪声和时间样本，损失函数先用旧策略的流匹配误差减去新策略的误差，将差值裁剪到 `[-3, 3]`，再对各组取平均、求指数，最后按 PPO 的方式裁剪比值。这个计算顺序来自作者的 [Gridworld 实现](https://github.com/akanazawa/fpo/tree/main/gridworld)。评估时从零向量开始生成动作，同一观测可得到相同动作。[论文与演示](https://flowreinforce.github.io/)

## 安装

首次安装时，从 RLinf-Hub 根目录克隆指定版本的 RLinf。如果同级目录已有这个版本的 `RLinf-fpo-core`，直接跳到下一步。

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf-fpo-core &&
  git -C ../RLinf-fpo-core checkout --detach 28dea4ba95a40111eb9e2c227d86fb63d329d083
```

每次打开 Bash，先从 Hub 根目录执行以下命令。版本检查通过后，终端会进入 RLinf 目录，并设置加载 FPO 扩展所需的变量。扩展注册的损失名称为 `algorithm.loss_type=fpo`。

```bash
fpo_project="$PWD/algorithms/fpo"
fpo_core="$PWD/../RLinf-fpo-core"
fpo_revision=28dea4ba95a40111eb9e2c227d86fb63d329d083
if [[ $(git -C "$fpo_core" rev-parse HEAD) == "$fpo_revision" ]]; then
  cd "$fpo_core" &&
    export FPO_PROJECT="$fpo_project" EMBODIED_PATH="$PWD/examples/embodiment" \
      PYTHONPATH="$fpo_project:$PWD${PYTHONPATH:+:$PYTHONPATH}" RLINF_EXT_MODULE=rlinf_fpo
else
  printf 'Expected RLinf %s in %s. Check the checkout path and retry from the Hub root.\n' "$fpo_revision" "$fpo_core" >&2
  false
fi
```

在 CUDA 主机上训练，先安装 MuJoCo-Warp 环境。以后复用此环境，执行 `source .venv/bin/activate` 即可。

```bash
bash requirements/install.sh embodied --env mujoco_warp &&
  source .venv/bin/activate
```

如果只在 Linux 上做 CPU 验证，在同一 RLinf 目录下用 Python 3.10 单独创建环境。以后使用 `source .venv-fpo-cpu/bin/activate` 激活。

```bash
python3.10 -m venv .venv-fpo-cpu &&
  source .venv-fpo-cpu/bin/activate &&
  python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 &&
  python -m pip install numpy==1.26.4 scipy==1.15.3 gymnasium==1.4.0 \
    mujoco==3.17.0 mujoco-warp==3.17.0 warp-lang==1.16.0 hydra-core==1.3.2 \
    ray==2.60.1 sortedcontainers huggingface-hub==0.36.2 regex pytest
```

## 运行训练与对照

在同一个终端启动单卡训练。默认使用 32 个并行环境，每轮各采样 64 步。每个动作经过 8 步欧拉积分，计算损失时再取 8 组独立的噪声和流时间。可分别通过 `actor.model.num_flow_steps` 和 `actor.model.num_cfm_samples` 调整。

```bash
python -m rlinf_fpo.train --config-path "$FPO_PROJECT/configs" \
  --config-name mujoco_warp_fpo runner.logger.log_path="$PWD/results"
```

每完成一轮采样就增加 2,048 个训练环境步。第一次更新后，在 TensorBoard 中确认 `train/actor/policy_loss` 和 `train/actor/fpo_ratio` 均为有限值。

以下命令在单卡上依次训练 FPO 和官方高斯 PPO。两者每轮各采样 256 个环境步，共训练三轮，再各评估两个 1,000 步的完整回合。两项训练都结束后，打开 TensorBoard 打印的网址，可分别查看两种策略的训练曲线。

```bash
short_run=(
  runner.max_epochs=3 runner.max_steps=3 runner.val_check_interval=3 runner.save_interval=3
  env.train.total_num_envs=8 env.train.max_steps_per_rollout_epoch=32
  env.eval.total_num_envs=2 env.eval.max_steps_per_rollout_epoch=1000
  actor.global_batch_size=64 actor.micro_batch_size=64 actor.model.hidden_dim=64
  algorithm.update_epoch=2 rollout.enable_torch_compile=false
)
mkdir -p "$PWD/results" &&
  comparison_dir=$(mktemp -d "$PWD/results/short-comparison.XXXXXX") &&
  python -m rlinf_fpo.train --config-path "$FPO_PROJECT/configs" \
    --config-name mujoco_warp_fpo "${short_run[@]}" "runner.logger.log_path=$comparison_dir/fpo" &&
  python "$EMBODIED_PATH/train_embodied_agent.py" --config-name mujoco_warp_ppo_mlp \
    "${short_run[@]}" "runner.logger.log_path=$comparison_dir/ppo" &&
  tensorboard --logdir "$comparison_dir"
```

## 验证

保留上述环境变量，运行 CPU 测试。

```bash
python -m pytest -q "$FPO_PROJECT/tests"
```

在 PyTorch 2.8.0 的 CPU 环境下，结果为 `8 passed`。测试覆盖配对分数及其梯度、掩码、动作边界、训练与评估采样、GAE，以及通过 RLinf 损失注册表执行的一次参数更新。

### 单卡训练

两次对照实验都使用一张 NVIDIA A40、PyTorch 2.6.0+cu124、MuJoCo-Warp 3.17.0 和 Warp 1.16.0。12 月 4 日跑完两种策略共用时 5 分 52 秒，12 月 8 日复跑用时 5 分 31 秒。第二次使用了修订后的确定性评估逻辑。表中回报为两个 1,000 步回合的均值。两次实验的日志标量和检查点权重均为有限值。

| 策略 | 每次训练环境步数 | 每次训练的 Adam 更新次数 | 12 月 4 日平均回报 | 12 月 8 日平均回报 |
|---|---:|---:|---:|---:|
| FPO | 768 | 24 | −338.59 | 99.55 |
| 高斯 PPO | 768 | 24 | −0.88 | −0.68 |

两种策略的环境种子均为 42，打乱 minibatch 均使用 `actor.seed=1234`。这个版本的 RLinf 使用各 worker 的随机数生成器初始化权重和采样动作。两次短训中，两种策略的回报排名发生了变化。FPO 有 11,526 个参数，高斯 PPO 有 274,188 个。

### CPU 仿真

激活 CPU 环境后，运行单进程 HalfCheetah 对照实验。模型种子为 1234，环境种子为 42。每种策略各采样 384 个训练步，执行 12 次 AdamW 更新。

```bash
mkdir -p results &&
  (cd results && python -m rlinf_fpo.cpu_benchmark --output cpu-comparison.json)
```

每次评估都从编号 10000–10003 的四个初始状态出发，每个回合运行 1,000 步。JSON 文件记录各回合的回报和均值。实测平均回报如下。

| 策略 | 训练前 | 更新 4 次 | 更新 8 次 | 更新 12 次 |
|---|---:|---:|---:|---:|
| FPO | −3.100 | −0.441 | −6.823 | 2.636 |
| 高斯 PPO | −0.460 | −0.497 | −0.563 | −3.509 |
