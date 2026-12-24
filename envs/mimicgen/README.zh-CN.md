# MimicGen Panda 叠方块

[English](README.md) | [简体中文](README.zh-CN.md)

在原生 MuJoCo 和 RLinf 0.3.0 的单个 CPU worker 中回放 [MimicGen](https://github.com/NVlabs/mimicgen/tree/c0fbff22ba40060f05a917a80817f3f5c20731e7) 的 `Stack_D0` 演示，逐步核对两边的状态和任务结果。示例只覆盖 Panda 单臂的 `demo_0`，不含训练、数据生成和 DexMimicGen 双臂任务。

## 安装

准备 Python 3.11、Git 和 uv。在 Hub 根目录安装 CPU 依赖，把[公开演示文件](https://huggingface.co/datasets/amandlek/mimicgen_datasets/blob/33016f8a62c02334f929f2913af8fdd2a8a129e1/source/stack.hdf5)下载到临时目录。演示文件自带模型 XML，网格资源随 robosuite 安装。

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/mimicgen/requirements.txt
export MIMICGEN_STACK_DATASET="$(mktemp -d)/stack.hdf5"
curl -fL https://huggingface.co/datasets/amandlek/mimicgen_datasets/resolve/33016f8a62c02334f929f2913af8fdd2a8a129e1/source/stack.hdf5 -o "$MIMICGEN_STACK_DATASET"
```

## 运行

在 Hub 根目录按[回放配置](configs/stack.yaml)启动独立进程。脚本启动本地 Ray 集群，在主进程和 worker 中分别加载仿真器。两边都用同一份 XML 和首帧的 45 维状态初始化，再以 20 Hz 逐步执行记录中的 7 维增量 `OSC_POSE` 动作，全程关闭渲染。

```bash
export PYTHONPATH="$PWD/envs/mimicgen${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1 MUJOCO_GL=disable
python -m mimicgen_hub.replay dataset="$MIMICGEN_STACK_DATASET"
```

检查 JSON 汇总中的 `reward_done_success="exact"`，确认 `native_worker_max_abs` 不超过 `1e-10`。只看原生仿真结果时，在命令末尾加上 `mode=native`。缺少可选组件 task zoo 的提示不影响叠方块任务。

## 验证与结果

在 macOS arm64 上使用 robosuite 1.4.1 和 MuJoCo 2.3.7，CPU 回放跑完了全部 87 步。两边的状态、奖励、结束标志和成功标志逐步一致。从 0 开始计数，第 82 步首次成功，最后 5 步均满足成功条件。

原生仿真的成功标志与演示文件里的稀疏奖励逐步吻合。状态各分量与记录值的最大绝对误差约为 0.003724。文件只保存动作执行前的状态，因此这项比较不含执行最后一步后的状态。原生仿真与 worker 之间的比较包含最后一帧。

沿用上面的环境变量。第一条命令只用本地构造的数据测试，第二条再用公开演示验证真实的 worker 回放。请确保已安装 pytest。

```bash
env -u MIMICGEN_STACK_DATASET python -m pytest -q envs/mimicgen/tests
python -m pytest -q envs/mimicgen/tests
```

离线测试预计通过 13 项、跳过 1 项。提供演示文件后，预计全部 14 项通过。
