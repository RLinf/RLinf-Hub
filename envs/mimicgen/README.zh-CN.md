# MimicGen Panda 叠方块

[English](README.md) | [简体中文](README.zh-CN.md)

在原生 MuJoCo 和 RLinf 0.3.0 的单个 CPU worker 中回放 [MimicGen](https://github.com/NVlabs/mimicgen/tree/c0fbff22ba40060f05a917a80817f3f5c20731e7) 的 `Stack_D0` 演示，逐步核对 Panda 的动作回放结果。示例只覆盖单臂演示 `demo_0`，不含训练、数据生成和 DexMimicGen 双臂任务。

## 安装

准备 Python 3.11、Git、curl 和 uv 0.7 或更高版本。所有命令都在 RLinf-Hub 根目录的同一终端中运行。先创建并激活 CPU 环境。

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/mimicgen/requirements.txt
```

只跑离线测试可直接跳到[验证与结果](#验证与结果)。要回放演示，先把[公开演示文件](https://huggingface.co/datasets/amandlek/mimicgen_datasets/blob/33016f8a62c02334f929f2913af8fdd2a8a129e1/source/stack.hdf5)下载到临时目录。文件自带模型 XML，网格资源随 robosuite 安装。

```bash
export MIMICGEN_STACK_DATASET="$(mktemp -d)/stack.hdf5"
curl -fL https://huggingface.co/datasets/amandlek/mimicgen_datasets/resolve/33016f8a62c02334f929f2913af8fdd2a8a129e1/source/stack.hdf5 -o "$MIMICGEN_STACK_DATASET"
```

## 运行

保持 `.venv` 激活并沿用上一步导出的 `MIMICGEN_STACK_DATASET`。回放命令默认加载 [configs/stack.yaml](configs/stack.yaml)。用 Hydra 参数 `dataset` 指定文件，默认模式为 `mode=worker`，只跑原生仿真可加上 `mode=native`。

```bash
export PYTHONPATH="$PWD/envs/mimicgen${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1 MUJOCO_GL=disable
python -m mimicgen_hub.replay dataset="$MIMICGEN_STACK_DATASET"
```

在 worker 模式下，检查 JSON 汇总中的 `"reward_done_success": "exact"`，确认 `native_worker_max_abs` 不超过 `1e-10`。缺少可选组件 task zoo 的提示不影响叠方块任务。

在 worker 模式下，主进程启动本地 Ray 集群。原生仿真与 worker 都从演示文件恢复模型 XML 和 45 维初始状态。主进程每次向 worker 发送一个 7 维增量 `OSC_POSE` 动作，回放结束后关闭仿真器。仿真控制频率为 20 Hz，全程关闭渲染。

## 验证与结果

在 Hub 根目录保持 `.venv` 激活，安装 pytest 后用本地构造的数据跑离线测试。

```bash
uv pip install pytest
PYTHONPATH="$PWD/envs/mimicgen${PYTHONPATH:+:$PYTHONPATH}" env -u MIMICGEN_STACK_DATASET python -m pytest -q envs/mimicgen/tests
```

离线测试全部通过，公开演示用例跳过。

下载演示文件并导出 `MIMICGEN_STACK_DATASET` 后，运行完整测试，验证本地 CPU worker 回放。

```bash
uv pip install pytest
export PYTHONPATH="$PWD/envs/mimicgen${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1 MUJOCO_GL=disable
python -m pytest -q envs/mimicgen/tests
```

在 macOS arm64 上使用 robosuite 1.4.1 和 MuJoCo 2.3.7，全部测试通过。Linux CPU 回放尚未验证。

原生仿真与 worker 执行了全部 87 个动作，状态、奖励、结束标志和成功标志逐步一致。从 0 开始计数，第 82 步首次成功，最后 5 步均满足成功条件。

原生仿真的成功标志与演示文件里的稀疏奖励逐步吻合。状态各分量与记录值的最大绝对误差约为 0.003724。文件只保存动作执行前的状态，因此这项比较不含执行最后一步后的状态。原生仿真与 worker 之间的比较包含最后一帧。
