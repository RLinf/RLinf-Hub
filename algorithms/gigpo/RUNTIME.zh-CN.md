# 在 ALFWorld 上运行 GiGPO

[English](RUNTIME.md) | [简体中文](RUNTIME.zh-CN.md)

本指南说明环境准备、配置检查、单 GPU 原生 FSDP2 Actor 训练、输出核查与实测记录。运行需使用 Linux 主机，先在 CPU 上完成安装与测试，再申请 GPU。已验证环境为 Python `3.11`、PyTorch `2.11.0+cu128`、Transformers `4.51.1` 和 Ray `2.50.0`。

## 1. 准备 RLinf

在 `RLinf-Hub` 根目录开始操作，并在仓库外部指定工作目录存放依赖、数据与输出：

```bash
export GIGPO_HUB_ROOT="$PWD"
export GIGPO_WORKSPACE="$HOME/rlinf-gigpo-workspace"
mkdir -p "$GIGPO_WORKSPACE"
```

本方案使用 Hugging Face 生成与原生 FSDP2，不依赖 SGLang 或 vLLM，因此可以直接用 `uv` 安装锁定版本的 RLinf `agentic` Python 依赖（适合 glibc 2.31 等无法安装 `manylinux_2_34` SGLang wheel 的主机）：

```bash
git clone https://github.com/RLinf/RLinf.git "$GIGPO_WORKSPACE/RLinf"
git -C "$GIGPO_WORKSPACE/RLinf" checkout db0a529cefa2e2423d9f08adc0f52751750a02c2
cd "$GIGPO_WORKSPACE/RLinf"
uv venv --seed --python 3.11 .venv-gigpo
source .venv-gigpo/bin/activate
uv sync --extra agentic --active
export RLINF_EXPECTED_ROOT="$PWD"
cd "$GIGPO_HUB_ROOT"
```

如果主机 glibc 版本不低于 2.34 且需要完整 RLinf Agent & LLM 环境，可参考锁定版本的 [RLinf 官方安装指南](https://github.com/RLinf/RLinf/blob/db0a529cefa2e2423d9f08adc0f52751750a02c2/docs/source-en/rst_source/start/installation.rst)，在 `$GIGPO_WORKSPACE/RLinf` 下执行 `bash requirements/install.sh agentic --engine sglang --venv .venv-gigpo`（系统依赖已就绪时再加 `--no-root`），随后执行 `source .venv-gigpo/bin/activate`、`export RLINF_EXPECTED_ROOT="$PWD"` 并 `cd "$GIGPO_HUB_ROOT"` 返回仓库根目录。

如需复用已有兼容环境与 RLinf 仓库，导出路径并激活虚拟环境：

```bash
export RLINF_EXPECTED_ROOT="<absolute-path-to-pinned-RLinf>"
source "<absolute-path-to-compatible-venv>/bin/activate"
```

核对 RLinf 提交版本，保存当前依赖清单，并在安装前预览额外依赖变更（若 dry-run 计划替换现有 PyTorch，先处理版本冲突再继续）：

```bash
export RLINF_EXPECTED_SHA=db0a529cefa2e2423d9f08adc0f52751750a02c2
test "$(git -C "$RLINF_EXPECTED_ROOT" rev-parse HEAD)" = "$RLINF_EXPECTED_SHA"
python -m pip freeze > "$GIGPO_WORKSPACE/dependencies-before.txt"
python -m pip install --dry-run -r algorithms/gigpo/requirements.txt
```

`algorithms/gigpo/requirements.txt` 会安装 `alfworld==0.4.2`、`textworld==1.8.0` 与 `gymnasium==0.29.1`，`torchvision` 由兼容的 RLinf 基础环境提供。确认依赖计划无冲突后安装：

```bash
python -m pip install -r algorithms/gigpo/requirements.txt
```

## 2. 准备参考仓库、权重与游戏

在 `RLinf-Hub` 根目录拉取锁定版本的 `langfengQ/verl-agent` 仓库（ALFWorld rollout 在运行时必需从中导入 `agent_system.environments.*` 并读取 `config_tw.yaml`，同时供一致性测试使用）、下载 TextWorld 版 ALFWorld 数据（无需 THOR 资产），并下载锁定版本的 `Qwen/Qwen2.5-1.5B-Instruct` 权重。如果本地已有对应资产，直接将相同环境变量指向已有路径并保留锁定版本即可：

```bash
git clone https://github.com/langfengQ/verl-agent.git "$GIGPO_WORKSPACE/GiGPO"
git -C "$GIGPO_WORKSPACE/GiGPO" checkout 20bd331bdbc9026a5668e11362178e10ab7400c8
export GIGPO_REFERENCE_ROOT="$GIGPO_WORKSPACE/GiGPO"
export ALFWORLD_DATA="$GIGPO_WORKSPACE/alfworld"
alfworld-download --data-dir "$ALFWORLD_DATA"
export GIGPO_MODEL_PATH="$GIGPO_WORKSPACE/Qwen2.5-1.5B-Instruct"
python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306", local_dir=os.environ["GIGPO_MODEL_PATH"])'
export GIGPO_GAMEFILE="$ALFWORLD_DATA/json_2.1.1/valid_seen/pick_and_place_simple-Book-None-SideTable-329/trial_T20190908_050633_745514/game.tw-pddl"
test -f "$GIGPO_GAMEFILE"
```

已验证权重为 [Qwen/Qwen2.5-1.5B-Instruct revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)，搭配上方 book 任务。更换其他模型或任务时，`online_alfworld.py` 的基线成功校验可能无法通过。

## 3. 注册扩展并检查配置

在 `RLinf-Hub` 根目录导出 `PYTHONPATH` 与 `RLINF_EXT_MODULE`，验证幂等注册与命令行帮助：

```bash
export GIGPO_OUTPUT_DIR="$GIGPO_WORKSPACE/native-run"
export PYTHONPATH="$RLINF_EXPECTED_ROOT:$PWD/algorithms/gigpo:$GIGPO_REFERENCE_ROOT:$GIGPO_REFERENCE_ROOT/agent_system/environments/env_package/alfworld${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=gigpo.runtime
python -c 'import gigpo.runtime; gigpo.runtime.register(); gigpo.runtime.register(); print("registration PASS")'
python -m gigpo.scripts.native_alfworld --help
```

预期先输出 `registration PASS`，再打印命令行用法。随后在不加载模型的前提下解析全部三份 Hydra 配置：

```bash
python - <<'PY'
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
with initialize_config_dir(version_base=None, config_dir=str(Path("algorithms/gigpo/configs").resolve())):
    for name in ("native_alfworld", "online_alfworld", "grpo_comparison"):
        cfg = compose(config_name=name)
        OmegaConf.resolve(cfg)
        print(name, cfg.algorithm.adv_type, cfg.algorithm.group_size, cfg.actor.fsdp_config.strategy)
PY
```

预期依次输出 `native_alfworld gigpo 16 fsdp2`、`online_alfworld gigpo 8 fsdp2` 和 `grpo_comparison grpo_dynamic 8 fsdp2`。扩展注册提供 `adv_type: gigpo`，策略损失继续使用 RLinf 原生 `loss_type: actor`。

[native_alfworld.yaml](configs/native_alfworld.yaml) 继承并覆写 [online_alfworld.yaml](configs/online_alfworld.yaml)，两者的核心配置如下：

| 配置项 | `native_alfworld.yaml` | `online_alfworld.yaml` 基础值 |
|---|---|---|
| `algorithm.group_size` | 每组 `16` 个 episode | 每组 `8` 个 episode |
| `gigpo.rollout_mode`、`gigpo.rollout_step_cap` | `constrained`，上限 `10` 轮 | `free_form`，上限 `50` 轮 |
| `gigpo.rollout_device` | `auto` | 由命令行自动设置（GPU 为 `auto`，`--updates 0` 为 `cpu`） |
| `algorithm.gamma`、`gigpo_mode`、`step_advantage_w` | `0.9`、`mean_norm`、`0.5` | `0.9`、`mean_norm`、`0.5` |
| `algorithm.sampling_params.temperature`、`repetition_penalty` | `1.0`、`1.0`（严格校验以保证 rollout 与 Actor 采样分布一致） | `1.0`、`1.0` |
| `actor.optim.optimizer`、`lr`、`clip_grad` | `sgd`、`1e-5`、`1.0` | `sgd`、`1e-5`、`1.0` |
| `algorithm.ratio_clip_eps`、`normalize_advantages`、`kl_beta`、`reinpp_kl_beta` | `0.2`、`false`、`0.0`、`0.0` | `0.2`、`false`、`0.0`、`0.0` |
| `gigpo.invalid_action_penalty_coef`、`history_length` | `0.1`，保留 `4` 条历史观测 | `0.1`，保留 `4` 条历史观测 |
| `actor.model.seq_length`、`data.max_prompt_length` | `4096`、`3500` token | `4096`、`3500` token |
| `actor.micro_batch_size`、`actor.pack_traj` | `1`、`false` | `1`、`false` |

启动前可通过 `GIGPO_SEED`（默认 `2026`）或 `GIGPO_STEP_ADVANTAGE_W`（默认 `0.5`）覆盖对应参数。修改其他配置项时，在 `algorithms/gigpo/configs/` 下复制一份 YAML 并通过 `--config` 传入。

## 4. 运行单次更新

在全新 GPU shell（例如仅暴露单张 GPU 的 Slurm 作业环境）中，从 `RLinf-Hub` 根目录激活虚拟环境并导出全部所需环境变量：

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
```

### 原生 `ReasoningRunner` 入口

使用 RLinf 原生 `ReasoningRunner` 启动 1 次完整 ALFWorld 分组更新（合法动作约束采样、每组 16 个 episode、每个 episode 上限 10 轮，单 GPU 上运行 1 个 Actor rank 与 1 个 HF rollout worker）：

```bash
python -m gigpo.scripts.native_alfworld --config algorithms/gigpo/configs/native_alfworld.yaml
```

核心运行行为如下：

- **输出文件**：生成包含 `steps: 1` 及策略版本 `0` 同步回执的 `native_summary.json`、`cleanup_report.json`，以及保存 token、行为 logprob、manifest 与原始 Anchor 信息的 `step-0-g0/` 目录。
- **启动前校验**：`native_alfworld.py` 与 `online_alfworld.py` 在启动前校验必要约束（`critic.use_critic_model=false`、SGD 配置、estimator 注册、采样参数及序列与 batch 边界）。
- **自定义采样适配**：如需在其他环境中复用自由文本 HF 采样器，见 [自由文本 rollout 接口](FREE_FORM_RUNTIME.zh-CN.md)。

### 在线评测入口与 GRPO 对照

在单 GPU 上运行在线评测脚本，依次执行自由文本基线采样、新采样训练更新与同种子复测：

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/online_alfworld.yaml --output "$GIGPO_WORKSPACE/online-run" --baseline-groups 1 --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

- 每次运行必须使用尚未存在的输出目录。每组基线包含 8 个 episode；若基线成功次数为 0，脚本返回 `BLOCKED_MODEL_CAPABILITY` 并停止。
- 命令行允许范围：基线组数 `1..16`、更新次数 `0..20`、每个 episode 上限 `1..50` 轮。`--updates 0` 只在 CPU 上跑基线能力检测（会加载模型与环境，不启动 GPU Actor）。
- `--precision bf16` 采用 BF16 计算并保留 FP32 主权重与梯度归约；`--precision fp32` 全程使用 FP32。Actor 与 rollout 均调用 RLinf 原生注意力后端选择（已验证环境中为 SDPA）。

保持相同资产、种子、精度与更新次数，运行原生 GRPO 对照：

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/grpo_comparison.yaml --output "$GIGPO_WORKSPACE/grpo-run" --baseline-groups 1 --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

[grpo_comparison.yaml](configs/grpo_comparison.yaml) 将 advantage 切换为 `grpo_dynamic`（`advantage_mode: trajectory`），其余 rollout、优化器与损失设置保持一致（在 `online_alfworld.yaml` 中设置 `GIGPO_ESTIMATOR=grpo` 效果相同）。

## 5. 检查输出与 Checkpoint

`online_alfworld.py` 会输出 `resolved_config.yaml`、`summary.json`、原始轨迹、Actor batch 与 manifest。验收运行前重点核对以下几项：

| 输出项 | 核查内容 |
|---|---|
| 运行状态以及基线与复测 `wins` | 校验状态与实际任务成功次数 |
| `effective_updates`、梯度与参数变化 | 实际产生有限且非零的优化更新 |
| 策略版本与权重同步回执 | Rollout 与 Actor 权重一致性（`max_weight_error`） |
| logprob 误差诊断 | 采样策略与 Actor 重算 logprob 的差异 |
| `runtime_source_sha256` 与 `resolved_config.yaml` | 完整包源码哈希与复现配置 |

如需导出最终模型与优化器状态，在复制的 YAML 中将 `gigpo.save_final_checkpoint` 设为 `true`（默认 `false`）。脚本会在 `<output>/checkpoint` 下写出原生 FSDP checkpoint（含 `model_state_dict/full_weights.pt` 与 `dcp_checkpoint/`），并在 `summary.json` 记录路径和策略版本。

数据构建与适配器的核心约束：

- **Anchor 与奖励**：采样前声明 episode 成员与轮数上限；Anchor 标识取动作前的原始观测；`rewards` 沿 episode 重复记录总回报，`step_rewards` 保留 `10 × won`，无效动作惩罚单独记录。
- **token 对齐**：`response_mask` 排除 prompt 与 padding token，第 `j` 个响应 token 对应 `j - 1` 位置的 logits。
- **manifest 版本与终止码**：manifest v1 要求自然终止；manifest v2 支持完整的定长截断前缀。终止码 `1`、`2`、`3` 分别表示观测到成功、独立观测到失败与完整截断前缀，环境终止、轮数截断与模型 EOS 始终分开记录。

## 基线复用与回放

复用策略版本 0 的已有基线，同时收集新的训练采样组：

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/online_alfworld.yaml --output "$GIGPO_WORKSPACE/online-reuse" --baseline-groups 1 --baseline-artifact "$GIGPO_WORKSPACE/online-run/baseline-0" --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

- 每个基线组传入互不相同的策略版本 0 产物目录（多目录直接追加在同一参数后）。
- 模型路径、采样模式、精度与注意力后端必须一致（缺少后端元数据的早期产物默认按 `eager` 处理）。
- 若要校验优化器回放，将 `--baseline-artifact` 替换为 `--replay-artifact`，保持 `--updates 1` 并为每个 rollout 组提供独立目录。回放使用 `weights_only=True` 仅加载张量，与 `--baseline-artifact` 互斥，成功后返回 `REPLAY_VALIDATION_PASS` 及 `fresh_online_learning: false`。

## 故障排查

| 现象 | 处理方法 |
|---|---|
| 导入失败或找不到 `alfworld-download` | 激活目标虚拟环境并在其中安装额外依赖。通过 `.pth` 共享基础库的环境可能缺少可执行脚本，可复用已下载数据或在可写环境中重新安装。 |
| 核心版本或资产检查失败 | 核对 `RLINF_EXPECTED_ROOT`、`GIGPO_REFERENCE_ROOT`、权重 revision 与 `GIGPO_GAMEFILE`。 |
| 返回 `BLOCKED_MODEL_CAPABILITY` | 检查基线轨迹与 `wins`，确认任务与模型权重无误后再提高 `--baseline-groups`。 |
| 输出目录已存在 | 指定尚未使用的输出路径，避免覆盖已有记录。 |
| 回放或 manifest 校验失败 | 核对模型、采样模式、精度、注意力后端、完整分组信息及终止码与轮数上限记录。 |
| CUDA 显存不足或 worker 异常 | 保留日志与 `summary.json`，检查 GPU 分配与 batch 配置，修复后更换新输出目录重跑。 |

## 验证

完整 CPU 环境与测试依赖安装步骤（含 `pip freeze` 与 `--dry-run` 预检）见 [README.zh-CN.md](README.zh-CN.md)。按该步骤安装 `algorithms/gigpo/requirements-test.txt` 并设置 `PYTHONPATH`、`RLINF_EXPECTED_ROOT`、`GIGPO_REFERENCE_ROOT` 与 `RLINF_EXT_MODULE=gigpo.runtime` 后，在 `RLinf-Hub` 根目录运行完整测试套件：

```bash
GIGPO_REQUIRE_REFERENCE_PARITY=1 python -m pytest -q algorithms/gigpo/tests algorithms/gigpo/integration_tests
```

全部用例应通过（退出码为 `0`），并实际执行强制参考一致性用例。内置 ALFWorld 回归样本（`algorithms/gigpo/tests/fixtures/alfworld_success.json`）包含 4 个由脚本动作获得的确定性成功 episode，用于适配器回归验证；配置测试使用临时资产路径加载仓库 YAML，不加载模型权重。

如需用自行录制的产物复核，将 `GIGPO_SUCCESS_ARTIFACT` 设为包含 4 个成功 episode 的 `summary.json` 与 `trajectories.jsonl` 目录，将 `GIGPO_PRODUCTION_CONFIG` 设为对应的 `resolved_config.yaml`，再重跑 `pytest`。

## 实测记录

### 单 GPU 原生 `ReasoningRunner` 冒烟结果（已验证发布版）

- **配置**：单张 NVIDIA A40、`Qwen/Qwen2.5-1.5B-Instruct`、FP32/SDPA、每组 32 个 episode、每个 episode 上限 20 轮、连续 2 次更新。
- **episode 结果**：第 0 步获得 8 次自然成功、24 次上限截断；第 1 步获得 4 次自然成功、28 次上限截断。
- **训练指标**：两步均产生有限非零的 GiGPO advantage 与梯度，参数实际更新，339 个张量权重同步误差为零。第 0 步与第 1 步的 rollout 与 Actor logprob 最大误差分别为 `0.00007820` 与 `0.00006151`，均低于 `0.0002` 上限。`ReasoningRunner` 正常退出、worker 清理以及两轮 GPU 释放与重初始化全部通过。

### 重构前原型记录（仅供参考）

重构前原型（含独立的双 GPU 实现，本单 GPU 发布版未纳入）曾以零跳过通过 181 个 CPU 与真实产物测试，并在 `Qwen/Qwen2.5-1.5B-Instruct` 上记录了以下实验结果：

| 实验 | 实测结果 |
|---|---|
| 单 GPU，BF16，10 次新采样更新 | 10/10 次有效更新；策略版本 10；339 个张量精确同步；最大 / 平均 logprob 误差 `0.684973240` / `0.023720798`；成功次数由 `3/8` 变为 `2/8` |
| 双 GPU，BF16，新采样更新（独立原型） | 两个 rank 均有非零梯度与参数变化；权重精确同步；最大 logprob 误差 `0.599838495` / `0.441101074`；前后成功次数均为 `4/16` |
| BF16 GiGPO / 原生 GRPO 回放对照 | Actor 输入逐字节一致，完整 logprob 诊断完全相同：33,919 个有效 token 最大误差 `0.476049900`，平均误差 `0.023549408` |
| 原生 HF / FSDP BF16 诊断 | SDPA 下整段前向结果一致；KV cache 与整段前向最大误差 `0.128802` / `0.143326`，原生归一化误差 `0.132294` / `0.144482` |

早期另有一组单 GPU A800 FP32 实验，测得梯度范数 `7.8687615`、最大参数变化 `9.23872e-7`、339 个张量精确同步，前后成功次数均为 `3/16`。

### 实测边界说明

- 上述 GPU 记录均为短周期工程冒烟测试，用于验证信用分配、权重同步与优化更新链路，不包含任务级学习曲线或论文级基准复现。
- 即使权重与 dtype 完全一致，BF16 的 KV cache 解码与整段训练前向仍存在数值差异，更换模型权重或硬件后需保留完整 token logprob 诊断并单独验证。
- 原生 GRPO 对照共用本目录的 rollout 与 Actor 链路，用于单独对比 advantage 估计器效果。
