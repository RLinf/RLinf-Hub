# HumanoidMimicGen G1 按钮任务

[English](README.md) | [简体中文](README.zh-CN.md)

在 [HumanoidMimicGen](https://github.com/NVlabs/humanoidmimicgen) 原生环境和 RLinf 0.3.0 的单个 CPU worker 中，回放同一段 G1 `LMPushButton` 录制动作，逐步对照结果。

## 安装

先安装 Python 3.12、Git 和 uv。在 Hub 根目录创建虚拟环境并安装 CPU 依赖，再用随依赖安装的 `hf` 命令从[公开 replay 数据集](https://huggingface.co/datasets/linkenv/humanoidmimicgen-g1-nine-task-action-replay)下载 G1 episode 的数据和元数据。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/humanoid_mimicgen/requirements.txt
hf download linkenv/humanoidmimicgen-g1-nine-task-action-replay \
  --repo-type dataset --revision 64f43f1b72901dabec2c504fd608357529a7d631 \
  --include 'datasets/02_push_button/meta/*' --include 'datasets/02_push_button/data/*/*' \
  --local-dir "$PWD/hmg-replay"
```

## 运行

在 Linux 上使用 MuJoCo 3.2.6。回到 Hub 根目录并保持之前的虚拟环境处于激活状态。启动命令默认使用 EGL，回放时关闭渲染。原生环境和 worker 会执行 `episode_000000` 中记录的同一组低层控制动作，并输出 JSON 摘要。

```bash
export RAY_ADDRESS=local RAY_TMPDIR=/tmp
export MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/envs/humanoid_mimicgen${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES="" python -m humanoid_mimicgen_hub.replay dataset="$PWD/hmg-replay/datasets/02_push_button"
```

## 验证

在 Hub 根目录运行离线测试，检查 Hydra 配置加载、录制动作回放和任务校验。测试无需仿真资源，也无需启动 Ray。

```bash
uv pip install pytest
PYTHONPATH="$PWD/envs/humanoid_mimicgen${PYTHONPATH:+:$PYTHONPATH}" \
  python -m pytest -q envs/humanoid_mimicgen/tests
```

离线测试应全部通过。1,249 步回放中，两边的 reward、termination、truncation 和任务成功标志一致。JSON 摘要中的 `native_worker_max_abs` 为 `0.0`。首次判定成功是第 360 步（从 0 开始计数），共 20 步成功，最后一步为未成功。

同一命令还会报告原生回放与数据集中保存的轨迹之间，各状态分量的最大绝对差。第 338 步首次超过上游播放器的绝对容差 `1e-5`。训练、GPU 仿真和保存轨迹的精确复现尚未验证。
