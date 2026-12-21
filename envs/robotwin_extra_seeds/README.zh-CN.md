# RLinf 的 RoboTwin adjust_bottle 扩充 seed

[English](README.md) | [简体中文](README.zh-CN.md)

本目录为 RLinf 中的 [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) 再提供 513 个 `adjust_bottle` 初始状态。RLinf 的 `train_seeds.json` 在 0–1262 里列了 1000 个 `adjust_bottle` seed；这里补上 1263–1902 中通过 RoboTwin 自带专家判据的 seed，格式相同，供 RLinf 的 `seeds_path` 使用。本目录从 [RLinf#1952](https://github.com/RLinf/RLinf/pull/1952) 迁来，筛选方法见 [RLinf#1951](https://github.com/RLinf/RLinf/issues/1951)。

## 支持范围

- **RLinf 版本**：`main`（`2596b45`）。
- **上游**：RoboTwin `0008ae6`，任务配置 `demo_clean`，本体 aloha-agilex，SAPIEN 3.0.1，cuRobo 规划器。
- **功能**：一份 seed 文件，任何 RoboTwin `adjust_bottle` 训练配置都能把 `seeds_path` 指向它；一条用 RLinf PPO 训练配置启动的命令；以及生成这份文件的筛选脚本。
- **限制**：只有一个任务，在 `demo_clean` 下筛选，未覆盖 `demo_randomized`。

## 目录结构

```text
envs/robotwin_extra_seeds/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   └── extra_seeds.yaml   # env.train 下的 seeds_path 片段
├── seeds/
│   └── adjust_bottle_extra_seeds.json
├── robotwin_extra_seeds/
│   ├── __init__.py        # SEEDS_PATH
│   └── screen.py          # 筛选脚本（入口）
└── tests/
    └── test_robotwin_extra_seeds.py
```

## 安装

在 RLinf 仓库里安装 RoboTwin，再按 RLinf 的 [RoboTwin 示例](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/robotwin.html)下载 RoboTwin 资产和 Pi0.5 SFT 权重：

```bash
bash requirements/install.sh embodied --model openpi --env robotwin
```

seed 文件是纯数据，`requirements.txt` 不额外加包。

## 使用

把训练配置的 `env.train.seeds_path` 指向 `envs/robotwin_extra_seeds/seeds/adjust_bottle_extra_seeds.json`。下面的命令用 RLinf 的 `robotwin_adjust_bottle_ppo_openpi_pi05` 训练配置，只在命令行覆盖这一项；`configs/extra_seeds.yaml` 是同一项的配置片段，供需要组合它的训练配置使用。这份训练配置从 `$REPO_PATH` 读评测 seed，RLinf 的 RoboTwin 环境还要导入 RoboTwin 的模块；`train_embodied_agent.py` 两者都不处理，所以要像 RLinf 的 `sim_env.sh` 那样导出 `REPO_PATH`，并把两个仓库加进 `PYTHONPATH`。在 RLinf-Hub 根目录下填好 RoboTwin 和权重路径后启动：

```bash
export RLINF_HUB_PATH="$PWD"
export RLINF_PATH=<path-to-RLinf>
export ROBOTWIN_PATH=<path-to-RoboTwin>
export REPO_PATH="$RLINF_PATH"
export PYTHONPATH="$RLINF_PATH:$ROBOTWIN_PATH${PYTHONPATH:+:$PYTHONPATH}"
export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
python "$EMBODIED_PATH/train_embodied_agent.py" \
    --config-path "$EMBODIED_PATH/config" \
    --config-name robotwin_adjust_bottle_ppo_openpi_pi05 \
    env.train.seeds_path="$RLINF_HUB_PATH/envs/robotwin_extra_seeds/seeds/adjust_bottle_extra_seeds.json" \
    env.train.assets_path="$ROBOTWIN_PATH" \
    env.eval.assets_path="$ROBOTWIN_PATH" \
    actor.model.model_path=<path-to-pi05-checkpoint>
```

`<path-to-RLinf>` 是 RLinf 仓库，`<path-to-RoboTwin>` 是放好已下载资产的 RoboTwin 仓库，`<path-to-pi05-checkpoint>` 是 `RLinf-Pi05-RoboTwin-SFT-adjust_bottle` 权重。

想同时用两组 seed，把两份 `success_seeds` 列表合并进同一格式的文件即可。

重新筛选时，在 RoboTwin 仓库（`<path-to-RoboTwin>`）里运行脚本，`<path-to-RLinf-Hub>` 填 RLinf-Hub 根目录的绝对路径。脚本每个 seed 追加一行 JSONL 记录，中断后接着跑，并跳过 `--out` 里已有的 seed，所以每份任务配置各用一个 `--out` 文件：

```bash
export RLINF_HUB_PATH=<path-to-RLinf-Hub>
cd <path-to-RoboTwin>
PYTHONPATH="$RLINF_HUB_PATH/envs/robotwin_extra_seeds" python -m robotwin_extra_seeds.screen \
    --config task_config/demo_clean.yml --out screen.jsonl --seeds 1263-1902
PYTHONPATH="$RLINF_HUB_PATH/envs/robotwin_extra_seeds" python -m robotwin_extra_seeds.screen \
    --out screen.jsonl --write-seeds adjust_bottle_extra_seeds.json
```

判据与 RoboTwin 采集数据时相同：`setup_demo(seed)` 后执行 `play_once()`，`plan_success and check_success()` 为真才接受；出现任何异常（例如 `UnStableError`）都拒绝，记录里保留异常类型和信息。

## 验证与结果

按“使用”一节导出 `RLINF_PATH` 后，在 RLinf-Hub 根目录运行离线 CPU 测试：

```bash
PYTHONPATH="$PWD/envs/robotwin_extra_seeds:$RLINF_PATH" pytest -q envs/robotwin_extra_seeds/tests
```

在 `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero-rocm7.2` 镜像中用 RLinf `2596b45` 运行（CPU）：`20 passed`。测试覆盖三部分：

- seed 文件：格式、取值范围，以及与 RLinf 的 `train_seeds.json`、`eval_seeds.json` 都不重叠；
- 筛选脚本：`judge` 按 RoboTwin 的判据接受或拒绝 seed；中断留下半行记录后能接着筛；错误的 `--seeds` 范围会报错；`--write-seeds` 能还原出 seed 文件，遇到无法导出的记录文件会拒绝；
- RLinf：按“使用”一节的环境变量和命令行覆盖能组合出它的训练配置，配置片段指向 seed 文件，`RoboTwinEnv` 能从 RLinf 仓库外的 `seeds_path` 读到这些 seed。

筛选结果来自 RLinf#1951，本次迁移没有重跑：

- 用同一脚本重新筛选 seed 0–199，200 个结果中有 198 个与 `train_seeds.json` 一致：154 个两边都接受，44 个两边都拒绝；另有 2 个只在 `train_seeds.json` 中出现。
- 在 1263–1902 上，640 个 seed 中接受 513 个；119 个因 `UnStableError` 被拒，8 个因专家执行失败被拒。
- 每个被接受的 seed 都在 AMD GPU（ROCm）上用 RLinf 的 RoboTwin 环境重置过：直接对该 seed 调用 `setup_demo` 并渲染第一帧，绕开向量环境遇错改用 `seed + 1` 的重试。513 个全部通过；作为对照，16 个因 `UnStableError` 被拒的 seed 都没通过同样的检查。
