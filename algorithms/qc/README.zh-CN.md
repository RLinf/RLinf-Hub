# RLinf 的 Q-Chunking

[English](README.md) | [简体中文](README.zh-CN.md)

本项目把 state-based Q-Chunking 原型接入 RLinf 的 embodied SAC worker，包含 flow-matching actor、评价完整 action chunk 的 twin critic、Best-of-N 动作选择、chunk 内折扣奖励和终止感知 bootstrap target。算法介绍见 [Q-Chunking 论文](https://arxiv.org/abs/2507.07969)，原始代码见 [项目仓库](https://github.com/ColinQiyangLi/qc)。

## 支持范围

- **RLinf 源码：** commit `2596b45d517a85230add0882ef70e70509d5e0a8`。
- **环境配置：** state observation 的 ManiSkill PickCube，环境名为 `qc_maniskill`。
- **已实现路径：** action chunk 在线 actor-critic 训练和 Best-of-N 采样。worker 复用 RLinf replay buffer 和可选的示范数据混合器。

## 安装

在上述版本的 RLinf 源码目录中安装 embodied ManiSkill 环境，然后激活安装脚本创建的虚拟环境。

```bash
bash requirements/install.sh embodied --env maniskill_libero
source .venv/bin/activate
```

保持虚拟环境处于激活状态，切换到 RLinf-Hub 根目录，用 `uv pip` 检查项目依赖。QC 所需的 Python 包已由 RLinf 的 ManiSkill 环境提供。

```bash
uv pip install -r algorithms/qc/requirements.txt
```

## 运行

在 RLinf-Hub 根目录运行启动脚本，传入 RLinf 源码目录。脚本会为驱动进程和 Ray worker 设置 `EMBODIED_PATH`、`PYTHONPATH` 和 `RLINF_EXT_MODULE=qc`。

```bash
python algorithms/qc/launch.py /path/to/RLinf
```

配置使用 8 个训练环境和 4 个评估环境。每个 chunk 包含 4 步动作，policy 从 8 个候选 chunk 中选择，控制模式为 `pd_ee_delta_pos`。训练 rollout 采集 48 个原子步。评估运行 52 步，能覆盖 50 步的 episode 上限，又能被 4 整除。评估采样温度设为 1.0，以启用 Best-of-N。

## 对比 Chunk 长度与评估

分别运行长度为 1 和 4 的配置，在第 20 步保存权重。对照成功率时用累计采集的原子环境步数作为横轴，并记录更新次数和 replay 预热规则，因为较短的 chunk 会产生更多 replay 样本。使用混合 replay 时，用同一批示范为两种长度分别制作 checkpoint。

单 worker 配置每轮向 replay 写入一个 trajectory shard。两种 chunk 长度均预热 8 个 shard，预计在第 8 轮首次更新参数。

```bash
python algorithms/qc/launch.py /path/to/RLinf actor.model.num_action_chunks=1 runner.save_interval=20 runner.logger.experiment_name=qc_pick_cube_h1
python algorithms/qc/launch.py /path/to/RLinf actor.model.num_action_chunks=4 runner.save_interval=20 runner.logger.experiment_name=qc_pick_cube_h4
```

用训练时的 chunk 长度加载权重。以下命令使用默认日志目录，加载 h=4 实验第 20 步的 checkpoint，并输出 `eval/*` 指标。

```bash
python algorithms/qc/launch.py /path/to/RLinf runner.only_eval=true actor.model.num_action_chunks=4 runner.logger.experiment_name=qc_pick_cube_h4_eval runner.ckpt_path=../results/qc_pick_cube_h4/checkpoints/global_step_20/actor/model_state_dict/full_weights.pt
```

## 混合离线示范

下载固定版本的 [ManiSkill PickCube 示范](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/blob/bedb31208d5a03f343c2fbe329744856d7869724/demos/PickCube-v1.zip)，解压到 RLinf-Hub 根目录，或传入解压后的 `pd_ee_delta_pos` HDF5 文件绝对路径。配套 JSON 放在 HDF5 同目录。CPU 仿真需要可用的 Vulkan 渲染后端，无显示设备的主机可使用 Mesa lavapipe。

```bash
export RLINF_ROOT=/path/to/RLinf
PYTHONPATH="$RLINF_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  EMBODIED_PATH="$RLINF_ROOT/examples/embodiment" \
  python algorithms/qc/prepare_pickcube_demos.py \
  PickCube-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5 qc-demos --episodes 64
```

`--episodes 64` 从源数据中标为成功的轨迹里最多选取 64 条。脚本在 CPU 仿真中逐条重放，每条只重放一次。同一批复现成功的轨迹按 1 步和 4 步切分，保存到 `qc-demos/h1` 和 `qc-demos/h4`。`qc-demos/manifest.json` 记录源轨迹 ID 和实际执行的总步数。

写入示范缓冲区的动作会裁剪到仿真的归一化动作范围。用旧版转换器生成的示范缓冲区需要重新生成。

启用 RLinf 的示范 buffer。两个 buffer 都达到各自配置的最小样本量后，每个 batch 从在线 replay 和离线示范各采一半。

```bash
export QC_DEMO_PATH="$PWD/qc-demos/h4"
python algorithms/qc/launch.py "$RLINF_ROOT" actor.model.num_action_chunks=4 \
  '+algorithm.demo_buffer={enable_cache:true,cache_size:200,sample_window_size:200,min_buffer_size:1,auto_save:false,load_path:${oc.env:QC_DEMO_PATH}}'
```

运行对照组时，将 `QC_DEMO_PATH` 设为 `"$PWD/qc-demos/h1"`，并设置 `actor.model.num_action_chunks=1`。

## 验证

在 RLinf-Hub 根目录运行离线 CPU 测试。

```bash
PYTHONPATH="$PWD/algorithms/qc" pytest -q -p no:cacheprovider algorithms/qc/tests
```

预期输出为 `23 passed`。测试覆盖 chunked Bellman target、终止与截断、Best-of-N 评分、replay 张量形状、示范转换、稀疏奖励兼容性、PickCube 重置及重复注册。两种 chunk 长度均通过 Hydra 配置组合检查。

### 分布式冒烟测试

在 WSL2 上，RLinf 原生的 Ray 2.47.0 worker 完成了权重同步、PickCube 采样和 FSDP 更新。Actor 和 critic 在 1 张 RTX 4060 Laptop GPU 上训练，CPU 仿真使用 ManiSkill 3.0.0b22、SAPIEN 3.0.3 和 Mesa lavapipe。QC 配置通过 CPU bucket 同步权重。在这台机器上，CUDA bucket 的第二次同步改变了正在训练的 actor 参数。

### PickCube chunk 长度对照

这轮试跑用 1234 和 4321 两个训练 seed 对比 `h=1` 与 `h=4`。转换示范时使用 `--episodes 256`，共保留 65 条轨迹。实验用独立脚本在同一批 48 条示范上做 8,000 次 BC 更新，再用全部 65 条示范和在线 replay 混合训练。每组用 1 个训练环境，完成 30 次在线更新。四组均通过权重同步和 checkpoint 核对，记录的 114 个训练回合起点均无残留抓取标志。

所有 checkpoint 共用相同的 16 个评估起点。表中的环境步数按 replay 执行掩码累计。Seed 4321 的 `h=4` 组在第 30 次更新时实际执行了 1,438 步。

| 训练 seed | 在线更新次数 | h=1 环境步数 | h=4 环境步数 | h=1 成功次数 | h=4 成功次数 | h=1 平均回报 | h=4 平均回报 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1234 | 10 | 480 | 480 | 0/16 | 0/16 | 8.616 | 10.861 |
| 1234 | 20 | 960 | 960 | 0/16 | 1/16 | 6.299 | 8.297 |
| 1234 | 30 | 1,440 | 1,440 | 0/16 | 0/16 | 6.554 | 7.280 |
| 4321 | 10 | 480 | 480 | 0/16 | 1/16 | 5.925 | 7.451 |
| 4321 | 20 | 960 | 959 | 0/16 | 0/16 | 7.294 | 6.064 |
| 4321 | 30 | 1,440 | 1,438 | 0/16 | 0/16 | 7.175 | 8.058 |

这轮使用 PickCube 的归一化稠密奖励，四组最终 checkpoint 的评估成功次数均为 0/16。

用 Hub 的 pilot 配置和已保存的 BC 权重复跑 seed 4321 时，两组都完成了 30 次更新。`h=1` 实际执行 1,440 步，最终平均回报为 7.265。`h=4` 实际执行 1,437 步，最终平均回报为 7.394。两组均成功 0/16。这次 WSL2 复跑限制了本机 Ray 的资源用量。

### 复跑 PickCube 对照

激活 RLinf 虚拟环境后，在 Hub 根目录运行，并将 `RLINF_ROOT` 设为 RLinf 源码目录。CPU 仿真需要 Vulkan 渲染后端，FSDP 训练使用 1 张 GPU。下面的命令会转换示范、训练两种 chunk 长度和两个 seed，并评估各 checkpoint。如果将 [PickCube 示范](#混合离线示范)解压到了其他位置，请替换命令中的 HDF5 路径。每次复跑请将 `QC_PILOT_OUTPUT` 设为新的目录。

```bash
export RLINF_ROOT=/path/to/RLinf
QC_PILOT_OUTPUT="$PWD/outputs/qc-pilot"
export PYTHONPATH="$RLINF_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export EMBODIED_PATH="$RLINF_ROOT/examples/embodiment"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python algorithms/qc/prepare_pickcube_demos.py \
  PickCube-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5 \
  "$QC_PILOT_OUTPUT/demos" --episodes 256 || exit 1

for seed in 1234 4321; do
  export QC_RUN="$QC_PILOT_OUTPUT/seed-$seed"
  python algorithms/qc/pickcube_pilot.py "$QC_RUN" --seed "$seed" pretrain "$QC_PILOT_OUTPUT/demos" || exit 1
  for h in 1 4; do
    export QC_FLOW_INIT="$QC_RUN/bc/flow_h$h.pt"
    export QC_DEMO_PATH="$QC_PILOT_OUTPUT/demos/h$h"
    python algorithms/qc/launch.py "$RLINF_ROOT" --config-name qc_maniskill_pilot \
      "actor.seed=$seed" "actor.model.num_action_chunks=$h" "runner.logger.experiment_name=h$h" \
      'runner.logger.log_path=${oc.env:QC_RUN}' 'actor.flow_init_path=${oc.env:QC_FLOW_INIT}' || exit 1
  done
  python algorithms/qc/pickcube_pilot.py "$QC_RUN" --seed "$seed" evaluate || exit 1
done
```

每个 seed 的目录保存 BC 权重、第 10、20、30 次更新的 RLinf checkpoint 和 `metrics.csv`。评估也包含第 0 次更新的结果，使用 BC flow 权重和按 seed 初始化的 critic。CSV 按实际执行的环境步数记录两组指标。

### 稀疏奖励对照

各组从已保存的 BC 权重开始，用 65 条示范（共 714 步）混合在线 replay，完成 30 次在线更新。两个训练 seed 共用同一批 16 个评估起点。表中的步数只计入实际执行的动作。

| 训练 seed | 在线更新次数 | h=1 环境步数 | h=4 环境步数 | h=1 评估成功次数 | h=4 评估成功次数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1234 | 0 | 0 | 0 | 1/16 | 1/16 |
| 1234 | 10 | 480 | 480 | 0/16 | 1/16 |
| 1234 | 20 | 960 | 959 | 0/16 | 0/16 |
| 1234 | 30 | 1,440 | 1,439 | 0/16 | 0/16 |
| 4321 | 0 | 0 | 0 | 0/16 | 0/16 |
| 4321 | 10 | 480 | 480 | 0/16 | 2/16 |
| 4321 | 20 | 960 | 960 | 0/16 | 1/16 |
| 4321 | 30 | 1,440 | 1,440 | 0/16 | 0/16 |

只有 seed 1234 的 `h=4` 组在训练中采到成功回合，发生在第 10 次和第 20 次更新之间，共 1 个。在最初的 16 个评估起点上，四组最终 checkpoint 的成功次数均为 0/16。

### 使用稀疏奖励

运行上面的复跑命令前，先执行 `export QC_REWARD_MODE=sparse`，并把命令块里的 `QC_PILOT_OUTPUT` 改为新目录。转换示范、在线训练和评估都使用这个奖励设置。

PickCube 成功时奖励为 1，其余步为 0。启动器在混合 replay 前检查示范的 `manifest.json`。

训练完成后，可以用另外 32 个起点复测已保存的 checkpoint。环境重置和 PyTorch 采样都使用 seed 2000–2031。在刚才的 shell 中，从 Hub 根目录运行以下命令，`QC_PILOT_OUTPUT` 仍指向稀疏奖励实验的输出目录。

```bash
for seed in 1234 4321; do
  run="$QC_PILOT_OUTPUT/seed-$seed"
  QC_REWARD_MODE=sparse python algorithms/qc/pickcube_pilot.py "$run" --seed "$seed" evaluate \
    --reset-seed-start 2000 --eval-episodes 32 --output "$run/metrics_eval_2000_2031.csv" || exit 1
done
```

每份 CSV 有 8 行评估结果，覆盖两种 chunk 长度在第 0、10、20、30 次更新的结果。

在新增起点上，seed 1234 的 `h=4` 最终 checkpoint 成功 2/32，其余三组均为 0/32。同一训练 seed 在第 10 次更新后，两种 chunk 长度的排序与初次评估相反。两组训练 seed 的结果还不足以判断 chunk 长度对成功率的影响。
