# GiGPO（RLinf 接入）

[English](README.md) | [简体中文](README.zh-CN.md)

本目录将 [langfengQ/verl-agent](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8) 的 [Group-in-Group Policy Optimization（GiGPO，NeurIPS 2025）](https://arxiv.org/abs/2505.10978) 接入 RLinf，用于多轮 ALFWorld 训练。通过 `RLINF_EXT_MODULE` 注册 `adv_type: gigpo`，配合 RLinf 原生 FSDP2 Actor（`loss_type: actor`）与 Hugging Face ALFWorld rollout worker 运行。

## 支持范围

- **RLinf 版本**：commit `db0a529cefa2e2423d9f08adc0f52751750a02c2`
- **上游运行时与参考仓库**：[langfengQ/verl-agent](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8) commit `20bd331bdbc9026a5668e11362178e10ab7400c8`（ALFWorld rollout 运行时必需依赖，用于导入 `agent_system.environments.*` 与读取 `config_tw.yaml`，同时用于上游一致性测试）
- **锁定权重**：[Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- **注册接口**：通过 `RLINF_EXT_MODULE=gigpo.runtime` 注册 `adv_type: gigpo`（搭配 RLinf 原生 `loss_type: actor` 以及可选的 `adv_type: grpo_dynamic` 对照）
- **支持能力**：Linux 单 GPU 同卡 ALFWorld 训练（1 个原生 FSDP2 Actor rank 与 1 个 HF rollout worker，优化器为 SGD），并提供可复用的自由文本 HF 采样接口（详见 [自由文本 rollout 接口](FREE_FORM_RUNTIME.zh-CN.md)）
- **使用限制**：多 GPU Actor 切分、checkpoint 断点续训、序列打包与动态合批，以及空白环境的 GPU 端到端安装均尚未验证

## 目录结构

```text
algorithms/gigpo/
├── README.md
├── README.zh-CN.md
├── RUNTIME.md                  # 完整安装、启动、输出检查与实测记录
├── RUNTIME.zh-CN.md
├── FREE_FORM_RUNTIME.md        # 面向自定义环境的自由文本 HF 采样接口说明
├── FREE_FORM_RUNTIME.zh-CN.md
├── requirements.txt            # 叠加在 RLinf 之上的运行时额外依赖
├── requirements-test.txt       # 仅用于上游一致性测试的 TensorDict 依赖
├── configs/
│   ├── native_alfworld.yaml
│   ├── online_alfworld.yaml
│   └── grpo_comparison.yaml
├── gigpo/
│   ├── math/                   # 独立 GiGPO 数学计算与 batch 接口规范
│   ├── runtime/                # RLinf 扩展注册、FSDP2 Actor、ReasoningRunner 与 ALFWorld worker
│   └── scripts/                # 原生 Runner 与在线评测命令行入口
├── tests/                      # 离线 CPU 单元测试与上游参考一致性测试
└── integration_tests/          # RLinf 注册、数据传输、Actor 与 ALFWorld 集成测试
```

## 安装

下文命令均在 `RLinf-Hub` 根目录执行：

1. 按 [运行指南](RUNTIME.zh-CN.md) 第 1 节准备并激活兼容的 RLinf 环境。
2. 安装 GiGPO 运行时额外依赖（安装 `alfworld==0.4.2` 以提供 `alfworld-download`，并安装 `textworld==1.8.0` 与 `gymnasium==0.29.1`）：

```bash
python -m pip install -r algorithms/gigpo/requirements.txt
```

3. 按 [运行指南](RUNTIME.zh-CN.md) 第 2 节拉取运行时必需的 `langfengQ/verl-agent` 仓库（`GIGPO_REFERENCE_ROOT`，ALFWorld rollout 在运行时从中导入 `agent_system.environments.*` 并读取 `config_tw.yaml`），再下载 ALFWorld TextWorld 游戏资产与 `Qwen/Qwen2.5-1.5B-Instruct` 权重。

## 运行

完成 [运行指南](RUNTIME.zh-CN.md) 中的环境与资产准备后，在 `RLinf-Hub` 根目录激活 RLinf 虚拟环境、导出所需环境变量，并在单张已分配 GPU 上启动一次原生 `ReasoningRunner` 训练更新：

```bash
export GIGPO_WORKSPACE="$HOME/rlinf-gigpo-workspace"
export RLINF_EXPECTED_ROOT="$GIGPO_WORKSPACE/RLinf"
export GIGPO_REFERENCE_ROOT="$GIGPO_WORKSPACE/GiGPO"
export ALFWORLD_DATA="$GIGPO_WORKSPACE/alfworld"
export GIGPO_MODEL_PATH="$GIGPO_WORKSPACE/Qwen2.5-1.5B-Instruct"
export GIGPO_GAMEFILE="$ALFWORLD_DATA/json_2.1.1/valid_seen/pick_and_place_simple-Book-None-SideTable-329/trial_T20190908_050633_745514/game.tw-pddl"
export GIGPO_OUTPUT_DIR="$GIGPO_WORKSPACE/native-run"
source "$RLINF_EXPECTED_ROOT/.venv-gigpo/bin/activate"
export PYTHONPATH="$RLINF_EXPECTED_ROOT:$PWD/algorithms/gigpo:$GIGPO_REFERENCE_ROOT:$GIGPO_REFERENCE_ROOT/agent_system/environments/env_package/alfworld${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=gigpo.runtime
python -m gigpo.scripts.native_alfworld --config algorithms/gigpo/configs/native_alfworld.yaml
```

运行结束后，`$GIGPO_OUTPUT_DIR` 下会生成包含 `steps: 1` 的 `native_summary.json`、`cleanup_report.json` 及每步采样产物。配置参数、`online_alfworld` 在线评测入口、原生 GRPO 对照与 checkpoint 导出见 [运行指南](RUNTIME.zh-CN.md)；自定义环境接入自由文本采样器见 [自由文本 rollout 接口](FREE_FORM_RUNTIME.zh-CN.md)。

## 验证与结果

在 `RLinf-Hub` 根目录运行离线 CPU 单元测试（无需 RLinf 运行时或额外测试依赖）：

```bash
PYTHONPATH="$PWD/algorithms/gigpo" pytest -q algorithms/gigpo/tests
```

若要运行包含上游参考一致性与 RLinf 集成在内的完整 CPU 测试，需先激活 RLinf 虚拟环境，安装 `algorithms/gigpo/requirements-test.txt` 中的 `tensordict`，并配合锁定版本的 `langfengQ/verl-agent` 仓库（`GIGPO_REFERENCE_ROOT`）开启 `GIGPO_REQUIRE_REFERENCE_PARITY=1` 严格校验（未设置时，若缺少仓库或 `tensordict`，会跳过可选参考用例）。安装前先在仓库外保存环境快照并预览依赖变更：

```bash
export GIGPO_WORKSPACE="${GIGPO_WORKSPACE:-$HOME/rlinf-gigpo-workspace}"
export RLINF_EXPECTED_ROOT="${RLINF_EXPECTED_ROOT:-$GIGPO_WORKSPACE/RLinf}"
mkdir -p "$GIGPO_WORKSPACE"
source "$RLINF_EXPECTED_ROOT/.venv-gigpo/bin/activate"
python -m pip freeze > "$GIGPO_WORKSPACE/dependencies-before-tests.txt"
python -m pip install --dry-run -r algorithms/gigpo/requirements-test.txt
```

确认 dry-run 不会替换已有 PyTorch 后，安装测试依赖并在 `RLinf-Hub` 根目录运行两套测试：

```bash
export GIGPO_WORKSPACE="${GIGPO_WORKSPACE:-$HOME/rlinf-gigpo-workspace}"
export RLINF_EXPECTED_ROOT="${RLINF_EXPECTED_ROOT:-$GIGPO_WORKSPACE/RLinf}"
export GIGPO_REFERENCE_ROOT="${GIGPO_REFERENCE_ROOT:-$GIGPO_WORKSPACE/GiGPO}"
source "$RLINF_EXPECTED_ROOT/.venv-gigpo/bin/activate"
python -m pip install -r algorithms/gigpo/requirements-test.txt
export PYTHONPATH="$RLINF_EXPECTED_ROOT:$PWD/algorithms/gigpo:$GIGPO_REFERENCE_ROOT:$GIGPO_REFERENCE_ROOT/agent_system/environments/env_package/alfworld${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=gigpo.runtime
GIGPO_REQUIRE_REFERENCE_PARITY=1 python -m pytest -q algorithms/gigpo/tests algorithms/gigpo/integration_tests
```

全部用例应通过（退出码为 `0`），且强制参考一致性用例无跳过。

在单张 NVIDIA A40（FP32/SDPA、`Qwen/Qwen2.5-1.5B-Instruct`、每组 32 个 episode、每个 episode 上限 20 轮）上，原生 `ReasoningRunner` 冒烟测试连续完成 2 次更新，包含真实 ALFWorld 成功与上限截断回报、有限非零梯度、参数更新、339 个张量零误差权重同步，以及完整的 worker 清理与重初始化。第 0 步与第 1 步的 rollout 与 Actor logprob 最大误差分别为 `0.00007820` 和 `0.00006151`，均低于 `0.0002` 上限。详细实测记录与适用边界见 [运行指南](RUNTIME.zh-CN.md)。
