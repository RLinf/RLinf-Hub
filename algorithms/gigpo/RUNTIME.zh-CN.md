# 在 ALFWorld 上运行 GiGPO

[English](RUNTIME.md) | [简体中文](RUNTIME.zh-CN.md)

本指南默认使用合法动作约束的 ALFWorld 交互和 RLinf 原生 FSDP2 Actor，完成有界训练更新。需要 Linux 主机；先完成安装和 CPU 检查，再申请 GPU。保留的运行环境为 Python 3.11、Torch 2.11.0+cu128、Transformers 4.51.1 和 Ray 2.50.0。

## 1. 准备 RLinf

从 Hub 仓库根目录开始，选择保存依赖、下载资产和输出的目录：

```bash
export GIGPO_HUB_ROOT="$PWD"
export GIGPO_WORKSPACE="$HOME/rlinf-gigpo-workspace"
mkdir -p "$GIGPO_WORKSPACE"
```

新环境可使用固定版本[官方安装指南](https://github.com/RLinf/RLinf/blob/db0a529cefa2e2423d9f08adc0f52751750a02c2/docs/source-en/rst_source/start/installation.rst)中的 Agent & LLM 入口。它安装完整 agentic 依赖，本指南的 rollout 使用 HF 生成。以下命令仅用于新环境：

```bash
git clone https://github.com/RLinf/RLinf.git "$GIGPO_WORKSPACE/RLinf"
git -C "$GIGPO_WORKSPACE/RLinf" checkout db0a529cefa2e2423d9f08adc0f52751750a02c2
cd "$GIGPO_WORKSPACE/RLinf"
bash requirements/install.sh agentic --engine sglang --venv .venv-gigpo
source .venv-gigpo/bin/activate
export RLINF_EXPECTED_ROOT="$PWD"
cd "$GIGPO_HUB_ROOT"
```

也可复用兼容环境和仓库。将两个 `<absolute-path-...>` 替换为已有路径：

```bash
export RLINF_EXPECTED_ROOT="<absolute-path-to-pinned-RLinf>"
source "<absolute-path-to-compatible-venv>/bin/activate"
```

官方安装器可能安装系统包；只有主机已具备所需系统依赖，才添加 `--no-root`。验证主机的 glibc 为 2.31，可选的完整 Agentic/SGLang 安装因 SGLang wheel 要求 manylinux_2_34 而受阻。GiGPO 使用 HF 生成，无需 SGLang 或 vLLM；其核心依赖和额外依赖在该主机通过了解析 dry-run。GPU 测试复用了兼容环境，全新环境安装及该全新环境中的 GPU 运行仍未验证。

两种方式都需核对 core 版本，并先预览额外依赖解析结果：

```bash
export GIGPO_OUTPUT_DIR="$GIGPO_WORKSPACE/native-run"
export RLINF_EXPECTED_SHA=db0a529cefa2e2423d9f08adc0f52751750a02c2
test "$(git -C "$RLINF_EXPECTED_ROOT" rev-parse HEAD)" = "$RLINF_EXPECTED_SHA"
python -m pip freeze > "$GIGPO_WORKSPACE/dependencies-before.txt"
python -m pip install --dry-run -r algorithms/gigpo/requirements.txt
```

检查 dry-run 计划。若计划替换已有 Torch 构建，应先解决环境冲突，再安装。额外依赖包括 ALFWorld 0.4.2、TextWorld 1.8.0 和 Gymnasium 0.29.1；torchvision 由兼容的 RLinf 基础环境提供。确认计划兼容后安装：

```bash
python -m pip install -r algorithms/gigpo/requirements.txt
```

## 2. 准备参考仓库、权重和游戏

新资产目录从 Hub 根目录执行以下命令。已有资产可直接设置相同变量，仍需保留固定版本：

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

权重为 [Qwen/Qwen2.5-1.5B-Instruct，版本 989aa7980e4cf806f80c7fef2b1adb7bc71aa306](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)。示例选择已验证的放书任务。运行只需 TextWorld 资产，无需 THOR。更换游戏或模型可能触发成功基线门控。

## 3. 注册并检查配置

在 Hub 根目录设置 driver 与 worker 的扩展路径：

```bash
export PYTHONPATH="$RLINF_EXPECTED_ROOT:$PWD/algorithms/gigpo:$GIGPO_REFERENCE_ROOT:$GIGPO_REFERENCE_ROOT/agent_system/environments/env_package/alfworld:${PYTHONPATH:-}"
export RLINF_EXT_MODULE=gigpo.runtime
python -c 'import gigpo.runtime; gigpo.runtime.register(); gigpo.runtime.register(); print("registration PASS")'
python -m gigpo.scripts.native_alfworld --help
```

预期输出 `registration PASS` 和 CLI 用法。以下命令组合并解析三份 Hydra 配置，不加载模型：

```bash
python - <<'PY'
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
with initialize_config_dir(version_base=None, config_dir=str(Path("algorithms/gigpo/configs").resolve())):
    for name in ("online_alfworld", "grpo_comparison", "native_alfworld"):
        cfg = compose(config_name=name)
        OmegaConf.resolve(cfg)
        print(name, cfg.algorithm.adv_type, cfg.algorithm.group_size, cfg.actor.fsdp_config.strategy)
PY
```

预期输出分别为 `online_alfworld gigpo 8 fsdp2`、`grpo_comparison grpo_dynamic 8 fsdp2` 和 `native_alfworld gigpo 16 fsdp2`。扩展注册 `adv_type: gigpo`，policy loss 仍使用 RLinf 原生 `loss_type: actor`。训练入口通过原生 WorkerGroup API 启动自定义 Actor 和 rollout worker。

[在线配置](configs/online_alfworld.yaml)包含以下参数：

| 配置项 | 默认值及含义 |
|---|---|
| `algorithm.group_size` | 每组 8 个 episode |
| `algorithm.gamma`、`gigpo_mode`、`step_advantage_w` | `0.9`、`mean_norm`、`0.5` |
| `algorithm.sampling_params.temperature`、`repetition_penalty` | 均为 `1.0`；其他值在加载模型前报错。Rollout 显式覆盖模型生成默认值，确保行为策略与训练 logprob 使用相同分布。 |
| `actor.optim.lr`、`clip_grad` | SGD `1e-5`，梯度裁剪 `1.0` |
| `ratio_clip_eps`、`normalize_advantages`、`kl_beta`、`reinpp_kl_beta` | `0.2`、`false`、`0.0`、`0.0` |
| `gigpo.invalid_action_penalty_coef` | `0.1` |
| `gigpo.history_length`、`rollout_step_cap` | 4 条观察，最多 50 turn |
| `actor.model.seq_length`、`data.max_prompt_length` | 4096 和 3500 token |
| `actor.micro_batch_size`、`pack_traj` | `1`、`false` |

启动前可设置 `GIGPO_SEED`（默认 `2026`）或 `GIGPO_STEP_ADVANTAGE_W`（默认 `0.5`）。其他参数可在 `algorithms/gigpo/configs/` 中复制一份 YAML 后修改，再用 `--config` 指定。暂不支持 packing、动态 batch 和跨 rank 负载平衡。

## 4. 运行单次更新

在 GPU shell 中使用第 1–3 节的环境和导出变量。若调度器打开新 shell，需重新执行这些设置；通过调度器的设备环境仅暴露分配给本次运行的一张 GPU。

在已分配的 GPU 上，使用原生 ReasoningRunner 训练完整 ALFWorld 组。原生循环负责初始化 worker、同步 FSDP 权重 bucket、接收环境回报并训练 Actor。HF sampler 支持一个 rollout 实例和 SGD，暂不支持恢复环境状态。

```bash
export GIGPO_OUTPUT_DIR="$GIGPO_WORKSPACE/native-run"
python -m gigpo.scripts.native_alfworld --config algorithms/gigpo/configs/native_alfworld.yaml
```

更新完成后，`native_summary.json` 中应包含 `steps: 1`，同步记录的 policy version 为 `0`。`step-0-g0/` 保存 token、行为 logprob、manifest 和原始 Anchor 来源记录。需要调整更新次数和其他上限，可在 `algorithms/gigpo/configs/` 中复制配置，再修改 `runner.max_steps` 等字段。

native ALFWorld 配置会从环境给出的合法动作中采样，每组收集 16 个 episode，每个 episode 最多运行 10 步。Actor 用相同的合法 token 集合重算概率。任务能否成功仍取决于模型生成的动作序列。

原生入口检查配方明确声明的 critic、优化器和有界运行契约。固定版本 Core 的通用校验器要求内置 rollout 字段（包括 rollout.return_logprobs 和 runner.seq_length），这些字段不属于当前自定义 HF worker 配方；它还会改写 batch 大小并初始化 Cluster，因此原生入口保留较窄的校验边界。测量入口先补齐通用默认值，再调用该校验器。复制配置须保留原生配方的字段结构；此入口不支持任意 Core reasoning 配置。

支持布局为一张 GPU 上的一个 Actor rank 和一个 HF rollout 实例。原生 Runner 与测量 CLI 共用单 rank 权重同步 adapter，均不支持双 GPU。Adapter 复用原生 ReasoningRunner 执行完整 ALFWorld 组，完整上游 AgentLoop parity 不在已验证范围内。

在已分配的一张 GPU 上运行测量脚本，检查成功基线并使用配对种子评估：

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/online_alfworld.yaml --output "$GIGPO_WORKSPACE/online-run" --baseline-groups 1 --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

每次运行选择新的输出目录。每个基线组包含 8 个 episode。基线零成功返回 `BLOCKED_MODEL_CAPABILITY`；基线通过后，每个训练组都在权重同步后重新采样，训练结束再以相同种子评估。CLI 接受 1–16 个基线组、0–20 次更新和 1–50 turn。`--updates 0` 使用 CPU 运行能力基线，仍会加载模型和运行环境。

`--precision bf16` 使用 BF16 计算、FP32 主参数和梯度归约；`--precision fp32` 全程使用 FP32。Actor 和 rollout 使用 RLinf 原生 attention 解析器（当前保留环境中为 SDPA）。整段训练前向与 cache 生成可能存在数值差异，应检查保存的 logprob 诊断。

在一张 GPU 上运行原生 GRPO 对照，保持相同资产、种子、精度和更新次数：

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/grpo_comparison.yaml --output "$GIGPO_WORKSPACE/grpo-run" --baseline-groups 1 --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

[对照配置](configs/grpo_comparison.yaml)选择 `grpo_dynamic` 和 `advantage_mode: trajectory`，保留 rollout、优化器和 loss 设置。两种估计器使用相同无效动作代价，GiGPO 额外计算 step 和 Anchor 信用。在线配置中设置 `GIGPO_ESTIMATOR=grpo` 也会选择同一原生估计器。

## 5. 检查输出和 checkpoint

`online_alfworld` 测量脚本保存 `resolved_config.yaml`、`summary.json`、原始轨迹、Actor batch 和 manifest。原生 Runner 的输出见第 4 节。验收前检查：

| 输出 | 检查内容 |
|---|---|
| 运行状态、基线和后评估 wins | 门控结果与实测任务成功数 |
| `effective_updates`、梯度和参数变化 | 实际非零优化步数 |
| 策略版本与同步诊断 | Rollout 和 Actor 权重是否一致 |
| Logprob 误差诊断 | 采样策略与 Actor 概率差异 |
| 源码 hash 与解析后配置 | 复现输入 |

启动前在 YAML 中设置 `gigpo.save_final_checkpoint: true`，可导出最终模型与优化器状态；默认值为 `false`。原生 FSDP checkpoint 保存于 `output/checkpoint`，包含 `model_state_dict/full_weights.pt` 和 `dcp_checkpoint/`，summary 记录路径与策略版本。CLI 没有 resume 参数；该开关用于导出 checkpoint 证据。

Producer 在采集前声明 episode 成员和上限。Anchor 使用动作前原始观察，`rewards` 按 turn 重复 episode 回报，`step_rewards` 保留 `10 × won`，无效动作代价另行记录。Mask 排除 prompt 和 padding；响应 token `j` 使用位置 `j-1` 的 logits。Manifest v1 要求自然终止 episode，v2 接受具有显式上限的完整有界前缀。状态码 1、2、3 分别表示观察到的成功、有独立证据的失败、达到上限的完整前缀。环境终止、截断和模型 EOS 分别记录。

## 基线复用与回放

以下命令复用初始基线，训练组仍重新采样：

```bash
python -m gigpo.scripts.online_alfworld --config algorithms/gigpo/configs/online_alfworld.yaml --output "$GIGPO_WORKSPACE/online-reuse" --baseline-groups 1 --baseline-artifact "$GIGPO_WORKSPACE/online-run/baseline-0" --updates 1 --step-cap 50 --precision bf16 --expected-gpus 1
```

每个基线组提供一个独立的版本 0 产物，多个路径跟在同一个参数后。权重路径、模式、精度和 attention 后端必须匹配；缺少后端元数据的历史产物按 eager 处理。优化器回放将 `--baseline-artifact` 换成 `--replay-artifact`，保留 `--updates 1`，每个 rollout 组提供一个独立产物。Replay 使用 `weights_only=True` 读取仅含张量及基础类型的 PyTorch 文件，并拒绝可执行 pickle 对象。回放与基线复用互斥，回放结果为 `REPLAY_VALIDATION_PASS` 和 `fresh_online_learning: false`。

## 报错处理

| 现象 | 处理 |
|---|---|
| 导入失败或缺少 `alfworld-download` | 激活目标环境并安装运行时依赖。通过 `.pth` 共享基础包可能缺少可执行脚本，可复用已下载资产，或在可写环境中完整安装以恢复脚本。 |
| Core 版本或资产检查失败 | 核对 `RLINF_EXPECTED_ROOT`、`GIGPO_REFERENCE_ROOT`、权重版本和 `GIGPO_GAMEFILE`。 |
| `BLOCKED_MODEL_CAPABILITY` | 检查基线轨迹和 wins，核对任务与权重后再考虑增加有界基线组数。 |
| 输出目录已存在 | 使用新路径，保留已有证据。 |
| Replay 或 manifest 被拒绝 | 核对策略元数据和完整分组，保留终止与 cap 记录。 |
| CUDA 显存不足或 worker 失败 | 保留日志和 summary，核对资源分配与固定 batch 配置，解决原因后换新输出目录重跑。 |

## 验证

CPU 验证说明见 [README.zh-CN.md](README.zh-CN.md)。按上述步骤准备环境和参考仓库后，在 Hub 根目录运行完整 CPU 测试：

```bash
python -m pip freeze > "$GIGPO_WORKSPACE/dependencies-before-tests.txt"
python -m pip install --dry-run -r algorithms/gigpo/requirements-test.txt
```

检查本次测试依赖的 dry-run 计划。若它要求替换已有 Torch 构建，先解决冲突；确认兼容后安装并测试：

```bash
python -m pip install -r algorithms/gigpo/requirements-test.txt
GIGPO_REQUIRE_REFERENCE_PARITY=1 python -m pytest -q algorithms/gigpo/tests algorithms/gigpo/integration_tests
python .agents/skills/route.py check
```

pytest 应无失败退出，强制参考检查应实际执行。单独检查跳过项。route 检查也应成功退出。

默认 ALFWorld fixture 记录原始环境中脚本动作获得的四个成功 episode，用于确定性的 adapter 测试，不代表学习策略取得的结果。生产配置测试用临时资产路径加载仓库 YAML，只检查配置接口，不加载模型。分别检查通过和跳过数量；源码一致性测试核验参考仓库的固定 commit 与 hash。

若需检查自己的部署产物，可将 `GIGPO_SUCCESS_ARTIFACT` 设为包含四个成功 episode 的 `summary.json`、`trajectories.jsonl` 目录，将 `GIGPO_PRODUCTION_CONFIG` 设为生产 `resolved_config.yaml` 路径，再运行相同命令。

## 实测记录

当前单 GPU 原生候选已通过 A40 上的连续两次更新 smoke，使用 Qwen2.5-1.5B-Instruct、FP32/SDPA、每组 32 个 episode 和 20-turn 上限。第 0 步有 8 次自然成功、24 次上限截断；第 1 步有 4 次成功、28 次截断。两步的 GiGPO advantage 和梯度均有限且非零，参数均发生变化，339 个张量的权重同步误差均为零。Behavior/Actor logprob 最大误差分别为 `0.00007820`、`0.00006151`，低于 `0.0002`。Runner 正常退出、worker 清理和两轮 GPU 释放及重新初始化均通过。这些结果验证工程链路，两组样本不足以证明学习效果提升。

下表属于较早的冻结运行时，其中双 GPU 测量来自当时的独立实现，不能用于声明当前候选支持双 GPU。

WP2 验收基线通过 181 个 CPU 与真实产物测试，零跳过。冻结运行时版本 `9aabe516a04aec99f52c7cc80d3f0000cdc0d13b` 还使用 Qwen2.5-1.5B-Instruct 完成以下有界自由文本实验：

| 实验 | 实测结果 |
|---|---|
| 单 GPU，BF16，十次新采样更新 | 10/10 次有效更新；策略版本 10；339 个张量精确同步；最大/平均 logprob 误差 0.684973240/0.023720798；成功数由 3/8 变为 2/8 |
| 双 GPU，BF16，新采样更新 | 两个 rank 均有非零梯度和参数变化；精确同步；最大 logprob 误差 0.599838495/0.441101074；前后成功数均为 4/16 |
| BF16 GiGPO/原生 GRPO 回放对照 | Actor 输入逐字节一致，完整 logprob 诊断完全相同：33、919 个有效 token 的最大误差 0.476049900，平均误差 0.023549408 |
| 原生 HF/FSDP BF16 诊断 | SDPA 下整段前向结果相同；cache/整段前向最大误差 0.128802/0.143326，原生归一化误差为 0.132294/0.144482 |

保留的 A800 单 GPU FP32 实验记录梯度范数 7.8687615、最大参数变化 9.23872e-7、339 个张量精确同步，前后成功数均为 3/16。该历史实验缺少完整 Hub 指纹，无法归于上述冻结运行时。这些结果只证明有界工程链路，未证明任务成功率提升或论文级 benchmark 结果。

即使权重和 dtype 相同，BF16 的 KV cache 解码与整段训练前向仍有数值差异。原生 GRPO 对照共用本集成的 rollout/Actor 链路，不代表独立复现上游端到端训练。十次更新的最大误差是实测值，不能作为通用验收阈值。应保留完整 token 诊断，并单独验证其他权重和硬件。
