# VLABench flower insertion

[English](README.md) | [简体中文](README.zh-CN.md)

Replay Franka joint commands in a public [VLABench](https://github.com/OpenMOSS/VLABench) episode through a single RLinf worker. The default scene asks the robot to identify a flower from a language instruction and insert it into a vase. The worker returns a camera image, seven joint positions, the instruction, and a transition for each executed control.

## Installation

Start with a Linux RLinf environment at commit `28dea4ba95a40111eb9e2c227d86fb63d329d083` and a working EGL renderer. From this project directory:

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

The upstream downloader installs the objects and scenes into the VLABench checkout. Make both checkouts and the same Python environment available to the Ray worker.

## Usage

```bash
python -m vlabench_hub.replay
```

The default controls in `vlabench_hub/flower.csv` were recorded from the native simulator in episode 0 of `track_3_common_sense`. Each row contains seven joint targets in radians followed by the two finger positions in metres. To replay another trace, pass `actions=/absolute/path/to/controls.csv`. Select the public scene with `track` and `episode`.

The command prints the instruction and one JSON record per action chunk. VLABench reports zero scalar reward on this task. Its separate progress score counts grasping the requested flower and satisfying the vase containment condition. The worker stops a chunk on success or at `max_steps`, retains the final image, and waits for an explicit reset.

## Verification

```bash
python -m pytest -q tests/test_replay.py
VLABENCH_TEST_WORKER=1 python -m pytest -q tests/test_replay.py
```

The tests compare identical controls with a fresh native simulation. They check camera pixels and joint positions at chunk boundaries, the instruction, and every control's reward, progress, termination and truncation. A second scene ends at a two-step horizon inside the first chunk.

With MuJoCo 3.2.2, the reference replay reaches progress 0.5 after grasping the rose, then 1.0 on the 181st control, when the containment condition ends the episode. The scalar reward stays at zero. The controls use the native expert's grasp and approach followed by an adjusted gripper release.
