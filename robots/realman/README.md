# RealMan RM65 for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

## Overview

This project provides a joint position control driver for the RealMan RM65 six-axis arm in RLinf. It supports a single RM65 arm with joint-position MoveJ control and no gripper or camera. The Reach example trains an MLP policy with SAC on a mock RM65 arm and evaluates it on the real RM65 arm: starting from the zero pose, the RM65 arm moves its end flange within 5 mm of a target point in at most 100 steps.

| Component | Configuration |
|---|---|
| Arm | RM65-BI, controller firmware 1.7.1, [RM_API2](https://github.com/RealManRobot/RM_API2) 1.1.7 |
| Host | Linux connected to the RM65 arm over Ethernet or WiFi; NVIDIA GPU for training and evaluation |
| RLinf | [2596b45d](https://github.com/RLinf/RLinf/tree/2596b45d517a85230add0882ef70e70509d5e0a8) |

<details>
<summary>Directory layout</summary>

```text
robots/realman/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── assets/                          # result plots and real-arm videos
├── configs/
│   ├── rm65.yaml                    # robot config
│   ├── rm65_mock_sac_mlp_reach.yaml # SAC training on the mock arm
│   ├── rm65_mock_eval.yaml          # evaluation on the mock arm
│   ├── rm65_real_eval.yaml          # evaluation on the real arm
│   └── rm65_eval_base.yaml
├── realman/
│   ├── __init__.py
│   ├── robot.py                     # RM65 driver
│   ├── task.py                      # Reach task
│   ├── reach.py                     # goal sampling and kinematics
│   └── mock.py                      # in-memory SDK
└── tests/
```

</details>

## Observations and Actions

| Field | Description |
|---|---|
| Observation | 19 values: 6 joint angles, the 7-value flange pose, target XYZ, and the XYZ offset from the flange to the target in units of 3 cm. |
| Action | 6 values in `[-1, 1]`, each a joint increment relative to the measured angle, with a full scale of 0.34°. |
| Reward | Distance gained toward the target at each step (1 point per cm), minus action and time costs; 1 on success. |
| Success | The end flange is within 5 mm of the target; episodes end after 100 steps. |

For a custom task, see `RM65ReachTask` in [task.py](realman/task.py): `_obs()` builds the observation, `step()` computes the reward, and adding the class to `TASKS` at the end of the file registers it. The robot config stays [configs/rm65.yaml](configs/rm65.yaml).

## Hardware and Safety

1. Mount the RM65 arm, connect power and the emergency stop as described in the [RealMan manual](https://develop.realman-robotics.com/en/robot/quickUseManual/index.html), and connect the controller Ethernet port to the Linux host.
2. Put the host's wired interface on the controller subnet. The controller Ethernet port defaults to `192.168.1.18`. The commands below assign `192.168.1.100/24` to the first wired interface and check the route and connectivity (`dev` in the `ip route get` output should be `$IFACE`). The address is lost on reboot; `File exists` means it is already set. The SDK uses TCP port 8080.

   ```bash
   IFACE=$(ip -br link | awk '$1 ~ /^(en|eth)/ {print $1; exit}')
   sudo ip addr add 192.168.1.100/24 dev "$IFACE"
   ip route get 192.168.1.18
   ping -c 3 192.168.1.18
   ```

   When the controller is on WiFi, the router assigns its address, which is shown in the teach pendant network settings. Use that address in place of `192.168.1.18` below. The host must be on the same network.
3. Open the [teach pendant](https://develop.realman-robotics.com/en/robot/teachingPendant/armTeching/) in a browser (`http://192.168.1.18` over Ethernet by default). On the RM65 arm teaching page, press and hold the zero-pose button until all six joints stop at 0°. The Reach example starts from this pose.

| Item | Behavior |
|---|---|
| Motion permission | Evaluation on the real RM65 arm disables motion by default and requires `allow_motion=true`. |
| Joint limits | Each target must be within the controller joint limits and within 1° of the measured angle. In the Reach example, each joint stays within ±22° of its start angle. |
| Speed | Each step runs one blocking MoveJ at 5% of maximum speed. |
| Start pose | Reach does not home the arm. Each joint must start within 0.1° of `center_deg`. Use the same start pose in the [training](configs/rm65_mock_sac_mlp_reach.yaml) and [evaluation](configs/rm65_eval_base.yaml) configs. Both default to zero on all joints. |
| Faults | A failed move, a tracking error above 0.1° or joint drift above 0.02° stops the RM65 arm and ends the episode. |
| Stopping | During real-arm evaluation, Ctrl+C stops the RM65 arm: no new moves are sent, and the driver disconnects after the current step (at most 0.34°) finishes. Use the physical emergency stop in an emergency. |
| Workspace | The driver has no obstacle model. Clear the workspace before each run. |

## Setup and Run

Run all commands from the RLinf-Hub root in Bash.

### 1. Install

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf
git -C ../RLinf checkout 2596b45d517a85230add0882ef70e70509d5e0a8
conda create -n rm65 python=3.12 pip -y
conda activate rm65
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 \
    torch==2.11.0+cu130 torchvision==0.26.0+cu130
python -m pip install -e "../RLinf[embodied]" -r robots/realman/requirements.txt ../RLinf/cli
```

The `cu130` PyTorch wheels need NVIDIA driver 580 or later. With an older driver, pick a matching CUDA version on the [PyTorch install page](https://pytorch.org/get-started/locally/).

If this RLinf revision is already installed, activate that environment and set `REPO_PATH` to the absolute path of the RLinf checkout containing `cli/`. Omit `"$REPO_PATH/cli"` below if the `rlinf` CLI is already installed.

```bash
python -m pip install -r robots/realman/requirements.txt "$REPO_PATH/cli"
```

<details>
<summary>CPU-only host</summary>

A CPU-only host can run the offline tests and read-only checks; training and inference in this RLinf revision require a GPU.

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf
git -C ../RLinf checkout 2596b45d517a85230add0882ef70e70509d5e0a8
conda create -n rm65 python=3.12 pip -y
conda activate rm65
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
python -m pip install -r robots/realman/requirements.txt gymnasium scipy ray==2.61.0 'hydra-core<1.4.0.dev8' \
    einops icmplib lz4 zstandard aiohttp msgpack requests 'pydantic>=2' pybind11 \
    pytest opencv-python-headless nvidia-ml-py pillow
```

</details>

### 2. Register the extension

In each new terminal, after activating the Python environment, run:

```bash
export REPO_PATH="${REPO_PATH:-$(cd ../RLinf && pwd)}"
export PYTHONPATH="$REPO_PATH:$PWD/robots/realman:${PYTHONPATH:-}"
export RLINF_EXT_MODULE=realman
```

Check the driver on the mock RM65 arm. The output lists the shapes `(6,)` and `(7,)` and ends with `OK`:

```bash
python -c 'import realman; realman.register(); from toolkits.realworld_check.check_robot_parts import main; raise SystemExit(main())' \
    RealManRM65 --mock --arg address=192.0.2.1
```

### 3. Train on the mock RM65 arm

In the [training config](configs/rm65_mock_sac_mlp_reach.yaml), each episode starts from all-zero joint angles with a newly sampled target. Training runs 50 rounds and saves weights every 5 rounds, taking about 3 minutes on an RTX 5080.

```bash
export RM65_RUN_DIR="$PWD/outputs/rm65/reach"
RLINF_ROBOT_MOCKS=1 rlinf train robots/realman/configs/rm65_mock_sac_mlp_reach.yaml
```

### 4. Evaluate on the mock RM65 arm

Run one episode toward the fixed target used on the real RM65 arm, 150 mm from the start. When the end flange reaches the target, the log shows `eval/success_once=1`.

```bash
export RM65_WEIGHTS="$PWD/outputs/rm65/reach/rm65/checkpoints/global_step_50/actor/model_state_dict/full_weights.pt"
RM65_RUN_DIR="$PWD/outputs/rm65/eval" RLINF_ROBOT_MOCKS=1 rlinf eval robots/realman/configs/rm65_mock_eval.yaml
```

### 5. Evaluate on the real RM65 arm

Set the controller address and read the RM65 arm state with motion disabled. The output lists the shapes `(6,)` and `(7,)` and prints `OK` after disconnecting.

```bash
export RM65_ADDRESS=192.168.1.18
python -c 'import realman; realman.register(); from toolkits.realworld_check.check_robot_parts import main; raise SystemExit(main())' \
    RealManRM65 --arg "address=$RM65_ADDRESS" --arg allow_motion=False
```

Before the run, move the RM65 arm to the zero pose (step 3 of Hardware and Safety), close the teach pendant page, clear the workspace and keep the emergency stop within reach. `RM65_WEIGHTS` points to the weights from step 3; copy them first if training ran on another host. **The following command moves the RM65 arm:**

```bash
export RM65_WEIGHTS="$PWD/outputs/rm65/reach/rm65/checkpoints/global_step_50/actor/model_state_dict/full_weights.pt"
export RM65_RUN_DIR="$PWD/outputs/rm65/real-$(date +%Y%m%d-%H%M%S)"
rlinf eval robots/realman/configs/rm65_real_eval.yaml \
    cluster.node_groups.0.hardware.configs.0.allow_motion=true
```

The run uses the same target as step 4 and writes the distance at each step to `$RM65_RUN_DIR/rm65_distance.csv`.

## Results and Troubleshooting

Run the commands below in a terminal where step 2 has been run. The offline tests need no RM65 arm or GPU:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q robots/realman/tests
```

The benchmark runs the trained policy and random actions on the same 100 sampled targets (seeds 300000–300099). `RM65_WEIGHTS` must point to the weights from step 3 (see step 4); without it, the benchmark is skipped:

```bash
OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 RM65_BENCHMARK_WEIGHTS="$RM65_WEIGHTS" \
    python -m pytest -qs robots/realman/tests/test_task.py::test_seeded_benchmark
```

| Policy | Successes |
|---|---:|
| SAC (50 rounds, one reference run) | 95/100 |
| Random actions | 7/100 |

All episodes start from all-zero joint angles. SAC results vary between training runs; the table shows one of them.

On the real RM65-BI arm, the weights from step 3 completed two evaluation runs from all-zero joint angles. Both runs came within 5 mm of the target in 34 steps.

| Run | Steps | Initial distance | Final distance |
|---|---:|---:|---:|
| 1 | 34 | 149.99 mm | 4.84 mm |
| 2 | 34 | 150.00 mm | 4.88 mm |

![Distance to the goal at each step for two runs on the real RM65 arm](assets/rm65-hardware.png)

The video below shows one of the complete runs: the RM65 arm starts from the zero pose and stops within 5 mm of the target after 34 steps.

![The real RM65 arm completing the Reach example](assets/rm65-real-run.gif)

In a third run, pressing Ctrl+C at step 6 stopped the RM65 arm and ended the evaluation. A read-only check afterwards connected to the RM65 arm, read its state, and disconnected normally. The video below shows this run.

![Ctrl+C stopping the RM65 arm during real-arm evaluation](assets/rm65-real-ctrlc.gif)

The backgrounds of both videos were edited for privacy.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `Unknown robot type` or `No module named 'realman'` | Run the commands in step 2 in the current terminal. |
| `RM65 connection failed` | Check that `ping $RM65_ADDRESS` works and that the host is on the controller subnet. |
| `Environment variable 'RM65_WEIGHTS' not found` | Run the `export RM65_WEIGHTS=...` line from step 4 in the current terminal. |
| `Measured start differs from center_deg` | Move every joint to within 0.1° of the start pose. |
| pytest fails with `No module named 'lark'` | Keep `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`; a sourced ROS 2 environment adds pytest plugins. |
| Packages from `~/.local` shadow the conda environment | Run `export PYTHONNOUSERSITE=1` before installing and running. |
| `rlinf` connects to an existing Ray cluster | Run `unset RAY_ADDRESS`. |
| ROS 1 services stop when RLinf starts | This RLinf revision stops `roscore`, `rosmaster` and `rosout` when it loads a real-world task, including on the mock RM65 arm. Use a host without ROS 1 services. |
