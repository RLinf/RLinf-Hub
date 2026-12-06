# RoboFactory（RLinf 接入）

[English](README.md) | [简体中文](README.zh-CN.md)

通过 RLinf 的 ManiSkill 环境封装评测 [RoboFactory](https://github.com/MARS-EAI/RoboFactory) 桌面任务 `TwoRobotsStackCube-rf`。示例在单个 CPU 仿真环境中，根据状态观测联合控制两台 Panda 机械臂。

## 支持范围

- RLinf 0.4.0 [`db0a529`](https://github.com/RLinf/RLinf/commit/db0a529cefa2e2423d9f08adc0f52751750a02c2) 和 RoboFactory [`218216f`](https://github.com/MARS-EAI/RoboFactory/commit/218216f9d5b647cb12b7edaf68e396ffd878947c)。
- 策略读取 76 维状态向量，输出 16 维联合动作。脚本将联合动作拆成 ManiSkill 所需的两组动作，并记录 RLinf 的回合指标。
- 示例仅覆盖桌面场景下的 CPU 评测，需要 Vulkan 和官方桌面场景资源。训练、图像观测和 GPU 采样暂未覆盖。

## 安装

使用已激活的 Python 3.12 环境，并确保 Vulkan 可用。在 RLinf-Hub 根目录把两个依赖仓库克隆到同级目录。采用可编辑模式安装 RoboFactory，直接读取源码目录里的任务 YAML 和场景资源。

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf
git -C ../RLinf checkout --detach db0a529cefa2e2423d9f08adc0f52751750a02c2
git clone https://github.com/MARS-EAI/RoboFactory.git ../RoboFactory
git -C ../RoboFactory checkout --detach 218216f9d5b647cb12b7edaf68e396ffd878947c
python -m pip install -e ../RLinf -e ../RoboFactory -r envs/robofactory/requirements.txt
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('sparklexfantasy/RoboFactory_asset', 'scenes/table/table.glb', revision='58ad250efb3de75f956c852ba8ad50e7ca30409f', repo_type='dataset', local_dir='../RoboFactory/robofactory/assets')"
```

请安装本目录 `requirements.txt` 中指定的 ManiSkill 版本。RoboFactory 的训练依赖固定在较早的测试版，缺少 RLinf 环境封装所需的函数。

## 使用方式

```bash
python envs/robofactory/robofactory_rlinf/evaluate.py
```

默认用随机动作跑 3 个回合，种子为 0–2，每个回合最多 500 步。可通过命令行覆盖 `seed`、`episodes` 或 `max_episode_steps`。如需评测自定义策略，请把接收状态向量和 Gymnasium 联合动作空间的函数传给 `evaluate`。

## 验证与结果

```bash
python -m pytest -o pythonpath=envs/robofactory envs/robofactory/tests -q
ROBOFACTORY_LIVE_TESTS=1 python -m pytest -o pythonpath=envs/robofactory envs/robofactory/tests -q
```

在 PowerShell 中，先设置 `$env:ROBOFACTORY_LIVE_TESTS = "1"` 再运行 pytest，即可启用仿真测试。

在 Windows 11、Python 3.12、PyTorch 2.12.0+cpu、ManiSkill 3.0.0b22 和 SAPIEN 3.0.1 环境下，随机策略跑完了 3 个回合，均达到 500 步上限，成功率和平均回报均为 0.0。仿真测试使用相同的场景、种子和动作，对照原生 RoboFactory 环境的 4 步轨迹。
