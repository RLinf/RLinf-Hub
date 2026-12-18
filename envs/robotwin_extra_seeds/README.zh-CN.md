# RoboTwin adjust_bottle 扩充 seeds for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

本目录为 RLinf 中的 [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) 再提供 513 个 `adjust_bottle` 初始状态。RLinf 的 `train_seeds.json` 在 0–1262 里列了 1000 个 `adjust_bottle` seed；这里补上 1263–1902 中通过 RoboTwin 自带专家判据的 seed，格式相同，供 RLinf 的 `seeds_path` 使用。本目录从 [RLinf#1952](https://github.com/RLinf/RLinf/pull/1952) 迁来，筛选方法见 [RLinf#1951](https://github.com/RLinf/RLinf/issues/1951)。

## 支持范围

- **RLinf 版本：** `main`（`2596b45`）。
- **上游：** RoboTwin `0008ae6`，任务配置 `demo_clean`，本体 aloha-agilex，SAPIEN 3.0.1，cuRobo 规划器。
- **功能：** 任何 RoboTwin `adjust_bottle` 配方都能用 `seeds_path` 指向的 seed 文件、一份 PPO 示例配置，以及生成该文件的筛选脚本。
- **限制：** 只有一个任务，在 `demo_clean` 下筛选，未覆盖 `demo_randomized`。

## 目录结构

```text
envs/robotwin_extra_seeds/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── robotwin_adjust_bottle_ppo_openpi_pi05_extra_seeds.yaml
├── seeds/
│   └── adjust_bottle_extra_seeds.json
├── robotwin_extra_seeds/
│   ├── __init__.py        # SEEDS_PATH
│   └── screen.py          # 筛选脚本（入口）
└── tests/
    └── test_robotwin_extra_seeds.py
```

## 安装

在 RLinf 仓库里安装 RoboTwin，并按 RLinf 的 RoboTwin 示例准备资产：

```bash
bash requirements/install.sh embodied --model openpi --env robotwin
```

seed 文件是纯数据，`requirements.txt` 不额外加包。

## 使用

把配方的 `env.train.seeds_path` 指向该文件。示例配置继承 RLinf 的 `robotwin_adjust_bottle_ppo_openpi_pi05`：

```bash
export RLINF_HUB_PATH="$PWD"
export RLINF_PATH=/path/to/RLinf
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
python "$EMBODIED_PATH/train_embodied_agent.py" \
    --config-path "$PWD/envs/robotwin_extra_seeds/configs" \
    --config-name robotwin_adjust_bottle_ppo_openpi_pi05_extra_seeds
```

想同时用两组 seed，把两份 `success_seeds` 列表合并进同一格式的文件即可。

重新筛选时，在 RoboTwin 仓库里运行脚本。脚本每个 seed 追加一行 JSONL 记录，中断后可以接着跑：

```bash
cd /path/to/RoboTwin
PYTHONPATH="$RLINF_HUB_PATH/envs/robotwin_extra_seeds" python -m robotwin_extra_seeds.screen \
    --config task_config/demo_clean.yml --out screen.jsonl --seeds 1263-1902
PYTHONPATH="$RLINF_HUB_PATH/envs/robotwin_extra_seeds" python -m robotwin_extra_seeds.screen \
    --out screen.jsonl --write-seeds adjust_bottle_extra_seeds.json
```

判据与 RoboTwin 采集数据时相同：`setup_demo(seed)` 后执行 `play_once()`，`plan_success and check_success()` 为真才接受；出现任何异常（例如 `UnStableError`）都拒绝。

## 验证与结果

在 RLinf-Hub 根目录运行离线 CPU 测试：

```bash
PYTHONPATH="$PWD/envs/robotwin_extra_seeds:$RLINF_PATH" pytest -q envs/robotwin_extra_seeds/tests
```

测试检查文件格式和取值范围、与 RLinf 的 `train_seeds.json` 没有重叠、脚本的 `--write-seeds` 能从筛选记录还原出该文件，以及 RLinf 的 `RoboTwinEnv` 能从 RLinf 仓库外的 `seeds_path` 读到这些 seed。在 `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` 镜像中用 RLinf `2596b45` 运行（CPU）：`4 passed`。

筛选结果来自 RLinf#1951，本次迁移没有重跑：

- 在 0–199 上，筛选结果与 `train_seeds.json` 有 198/200 一致（154 个双方都接受，44 个双方都拒绝，2 个只有现有列表接受）。
- 在 1263–1902 上，640 个 seed 中接受 513 个；119 个因 `UnStableError` 被拒，8 个因专家执行失败被拒。
- 每个被接受的 seed 都在 AMD GPU（ROCm）上用 RLinf 的 RoboTwin 环境重置过：直接对该 seed 调用 `setup_demo` 并渲染第一帧，绕开向量环境遇错改用 `seed + 1` 的重试。513 个全部通过；作为对照，16 个因 `UnStableError` 被拒的 seed 都没通过同样的检查。
