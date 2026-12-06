# RoboFactory for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

Evaluate the [RoboFactory](https://github.com/MARS-EAI/RoboFactory) tabletop task `TwoRobotsStackCube-rf` through RLinf's ManiSkill environment wrapper. The example uses state observations and jointly controls two Panda arms in a single CPU simulator.

## Supported Scope

- RLinf 0.4.0 at [`db0a529`](https://github.com/RLinf/RLinf/commit/db0a529cefa2e2423d9f08adc0f52751750a02c2) and RoboFactory at [`218216f`](https://github.com/MARS-EAI/RoboFactory/commit/218216f9d5b647cb12b7edaf68e396ffd878947c).
- The policy receives a 76-value state vector and returns a 16-value joint action. The entry point decodes it into the two actions expected by ManiSkill and logs RLinf episode metrics.
- The recipe covers CPU evaluation on the tabletop scene. It requires Vulkan and the official table asset. Training, image observations, and GPU rollouts are outside this example's scope.

## Install

Use an activated Python 3.12 environment with Vulkan available. From the RLinf-Hub root, clone the pinned sources as sibling directories. The editable RoboFactory install keeps its task YAML and assets available in the source tree.

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf
git -C ../RLinf checkout --detach db0a529cefa2e2423d9f08adc0f52751750a02c2
git clone https://github.com/MARS-EAI/RoboFactory.git ../RoboFactory
git -C ../RoboFactory checkout --detach 218216f9d5b647cb12b7edaf68e396ffd878947c
python -m pip install -e ../RLinf -e ../RoboFactory -r envs/robofactory/requirements.txt
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('sparklexfantasy/RoboFactory_asset', 'scenes/table/table.glb', revision='58ad250efb3de75f956c852ba8ad50e7ca30409f', repo_type='dataset', local_dir='../RoboFactory/robofactory/assets')"
```

Use the ManiSkill version in this directory's requirements. RoboFactory's training requirements pin a beta that predates a function the RLinf wrapper imports.

## Usage

```bash
python envs/robofactory/robofactory_rlinf/evaluate.py
```

The default random-action baseline runs three episodes with seeds 0–2 and a 500-step limit. Override `seed`, `episodes`, or `max_episode_steps` on the command line. To evaluate a policy, pass a callable taking the state vector and the Gymnasium joint action space to `evaluate`.

## Verification and Results

```bash
python -m pytest -o pythonpath=envs/robofactory envs/robofactory/tests -q
ROBOFACTORY_LIVE_TESTS=1 python -m pytest -o pythonpath=envs/robofactory envs/robofactory/tests -q
```

In PowerShell, set `$env:ROBOFACTORY_LIVE_TESTS = "1"` before running pytest to enable the live test.

On Windows 11 with Python 3.12, PyTorch 2.12.0+cpu, ManiSkill 3.0.0b22, and SAPIEN 3.0.1, the baseline ran all three episodes to the 500-step limit. Its success rate and mean return were both 0.0. The live test compares four steps against the native RoboFactory environment on the same scene, seed, and actions.
