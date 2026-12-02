# VLABench 插花回放

[English](README.md) | [简体中文](README.zh-CN.md)

通过单个 RLinf worker 在 [VLABench](https://github.com/OpenMOSS/VLABench) 的公开场景中回放 Franka 关节指令。默认场景要求机器人根据语言描述选花并插入花瓶。每个动作块返回相机图像、七个关节位置、任务指令和每步控制的结果。

## 安装

使用 Linux、支持 EGL 的渲染环境，以及提交为 `28dea4ba95a40111eb9e2c227d86fb63d329d083` 的 RLinf。从本项目目录执行：

```bash
pip install -r requirements.txt
git clone https://github.com/OpenMOSS/VLABench.git
git -C VLABench checkout cf588fe60c0c7282174fe979f5913170cfe69017
git clone https://github.com/motion-planning/rrt-algorithms.git
git -C rrt-algorithms checkout 14e47963780affe3ff3bb9fc33a4b14e1a733e85
export PYTHONPATH="$PWD:$PWD/VLABench:$PWD/rrt-algorithms:${PYTHONPATH:-}"
export MUJOCO_GL=egl
python VLABench/scripts/download_assets.py
```

上游下载脚本将物体和场景解压到 VLABench 源码目录。Ray worker 需要能访问这两份源码并使用相同的 Python 环境。

## 使用

```bash
python -m vlabench_hub.replay
```

默认的 `vlabench_hub/flower.csv` 记录了原生模拟器在 `track_3_common_sense` 第 0 个场景的动作。每行前七列是关节目标角度（弧度），后两列是左右夹指的位置（米）。用 `actions=/absolute/path/to/controls.csv` 指定其他轨迹，用 `track` 和 `episode` 指定公开场景。

程序先输出指令，再按动作块输出 JSON。该任务的原生标量奖励为零，独立的进度指标分别记录目标花被抓起、目标花进入花瓶。任务成功或达到 `max_steps` 后，worker 停在最后一个有效动作并保留末帧，下次回放前需重置场景。

## 验证

```bash
python -m pytest -q tests/test_replay.py
VLABENCH_TEST_WORKER=1 python -m pytest -q tests/test_replay.py
```

测试在全新原生场景中回放同一组动作，对比任务指令、各动作块末帧的像素和关节位置，以及每一步的奖励、进度、成功终止与超时截断。第二个场景的步数上限为 2，用于检查在动作块中间触发的截断。

在 MuJoCo 3.2.2 上，参考轨迹抓住玫瑰后进度达到 0.5，第 181 步满足花瓶包含条件，进度达到 1 并结束。标量奖励全程为零。该轨迹沿用原生专家的抓取和靠近动作，并调整了松爪时机。
