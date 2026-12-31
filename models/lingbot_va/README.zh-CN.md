# LingBot-VA（RLinf 适配）

[English](README.md) | [简体中文](README.zh-CN.md)

本目录把 Robbyant [LingBot-VA](https://github.com/Robbyant/LingBot-VA) 世界动作模型接到 RLinf，只支持 LIBERO 推理评测。适配器通过 `RLINF_EXT_MODULE` 注册 `model_type: lingbotva`，并按原生分块协议驱动 RLinf 的 `LiberoEnv`：每个回合 reset 一次，生成一块动作并执行，把执行过的关键帧和完整原生动作块送入 `kv_update`，再生成下一块。

## 支持范围

- 标准 LIBERO（RLinf `LiberoEnv`），每个进程一个环境。
- 原生 LIBERO 分块布局：7 个动作通道、每块 4 个视频帧、每帧 4 个控制量。首块跳过模型预测的首帧，执行 12 步；之后每块执行全部 16 步。
- 观测转换：把 RLinf 旋转 180 度的相机张量恢复成 LingBot-VA 使用的上下翻转图像；KV 重放使用 robosuite 每步原始观测的上下翻转结果。
- 以 `model_type: lingbotva` 注册。训练、SFT、PPO/GRPO 的 logprob 与 value 均未实现，调用会抛 `NotImplementedError`。
- 在昇腾 950DT（2 x 96 GB，单 NPU 单进程）验证。`device_profile: ascend` 是可选设备补丁，位于 `lingbot_va/ascend/`。

## 版本

| 组件 | 版本或修订 |
|---|---|
| RLinf | `0.5.0.dev0`，提交 `3d303b1838cd96d3f41c66cc2f74711bdee8e5e8` |
| LingBot-VA 上游 | `7c6ffa9`（`wan_va` 包，模型代码未改） |
| 权重 | `robbyant/lingbot-va-posttrain-libero-long`，修订 `0e89d1e753019988aba484e8da2dc0810e264d9f` |
| RLinf 解释器 | Python 3.12，torch 2.13.0+cpu，torch_npu 2.13.0.post1+dev20261216，transformers 4.57.6，numpy 1.26.4，rlinf-libero 0.1.3，robosuite 1.4.1，mujoco 3.3.7 |
| 原生 worker 解释器 | Python 3.12，torch 2.13.0+cpu，torch_npu 2.13.0.post1+dev20261216（CANN 9.3），transformers 5.19.0，diffusers 0.42.1，numpy 2.3.5，easydict 1.15 |

## 为什么需要单独的 worker 进程

原生 LingBot-VA 服务需要 Transformers 5.x（UMT5）与 Diffusers 0.42.x，其 `huggingface_hub>=1.32` 要求与 RLinf embodied 环境固定的 Transformers 4.x（`huggingface_hub<1.0`）冲突。适配器因此使用两个解释器：RLinf 与 `LiberoEnv` 留在 RLinf 环境，`lingbot_va/native_worker.py` 运行在拥有已验证原生栈的解释器中。请求是管道上的长度前缀 pickle 消息，模型在块之间常驻，日志写入 `<save_root>/native_worker.log`。

## 目录结构

```text
models/lingbot_va/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   ├── lingbot_va.yaml            # RLinf 评测/rollout 的模型片段
│   └── libero_10_eval.yaml        # LIBERO-10 固定样例评测配置
├── lingbot_va/
│   ├── __init__.py                # RLINF_EXT_MODULE 的 register()
│   ├── adapter.py                 # LingbotVAActionModel 策略与动作选择
│   ├── backend.py                 # 原生 worker 的子进程客户端
│   ├── native_worker.py           # 在原生解释器中运行
│   ├── observation.py             # LIBERO 观测转换
│   ├── state.py                   # 每个回合的分块状态
│   └── ascend/                    # NPU 补丁（可选设备配置）
├── scripts/
│   └── eval_libero.py             # RLinf LiberoEnv 评测入口
└── tests/
    └── test_lingbotva.py
```

## 安装

### 1. RLinf 的 LIBERO 环境

按 RLinf 文档建好 embodied LIBERO 环境并准备 LIBERO assets（`rlinf-libero==0.1.3` 不自带 `libero/libero/assets`，需要通过 RLinf 的 LIBERO 准备步骤提供）。然后把本包加入导入路径：

```bash
export RLINF_HUB_PATH=/path/to/RLinf-Hub
export PYTHONPATH="$RLINF_HUB_PATH/models/lingbot_va${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=lingbot_va
```

`requirements.txt` 在 RLinf 解释器内不安装额外依赖。

### 2. LingBot-VA 源码与权重

把上游 LingBot-VA 克隆到修订 `7c6ffa9`，下载 `robbyant/lingbot-va-posttrain-libero-long` 修订 `0e89d1e753019988aba484e8da2dc0810e264d9f`。`LINGBOT_VA_REPO_PATH` 指向包含 `wan_va/` 的检出目录，`LINGBOT_VA_MODEL_ROOT` 指向权重目录。

### 3. 原生 worker 解释器

worker 解释器是第二个 Python 环境，装有上游 LingBot-VA 依赖和支持 Transformers 5.x 的加速栈。昇腾 950DT 上验证过的组合为 torch 2.13.0+cpu、torch_npu 2.13.0.post1+dev20261216（CANN 9.3）、transformers 5.19.0、diffusers 0.42.1、numpy 2.3.5 与 easydict 1.15。不要把这一组合装进 RLinf 环境。

### 4. 环境变量

```bash
export LINGBOT_VA_MODEL_ROOT=/path/to/lingbot-va-posttrain-libero-long
export LINGBOT_VA_REPO_PATH=/path/to/lingbot-va
export LINGBOT_VA_PYTHON=/path/to/native-worker/python
```

`configs/lingbot_va.yaml` 用这些变量读取 `model_path`、`lingbotva.repo_path`、`lingbotva.model_root` 与 `lingbotva.python_executable`。`easydict` 不在 worker 解释器默认路径时（例如用 `--target` 安装到单独目录），用 `model.lingbotva.extra_site_paths=[/path/to/pylib]` 传入。

## 在 RLinf 中注册

导出 `RLINF_EXT_MODULE=lingbot_va`，各 Ray worker 与评测入口都会导入本包并调用 `register()`。钩子调用 `rlinf.models.register_model("lingbotva", build_lingbotva, category="embodied")` 与 `SupportedModel.register("lingbotva")`，可重复调用。`register()` 延迟导入 RLinf，因此没有安装 RLinf 的原生 worker 也能导入 `lingbot_va.ascend`。

## 启动评测

`scripts/eval_libero.py` 是评测入口。它为指定的 LIBERO 任务和初态构造 RLinf 的 `LiberoEnv`，用 `rlinf.models.get_model` 构造策略并驱动分块循环，把每一步实际执行后的原始观测交给适配器。通用 RLinf 分块 worker 只传块末的包装观测，无法推进 LingBot-VA 的 KV cache。

```bash
cd "$RLINF_HUB_PATH/models/lingbot_va"
python scripts/eval_libero.py   eval.task_id=0 eval.init_state_index=0 eval.max_chunks=2   eval.output_dir=./runtime/lingbot_va/eval-idx0   model.lingbotva.extra_site_paths=[/path/to/easydict-site]
```

- `eval.max_chunks=null`（默认）跑到成功或 `max_episode_steps`；`eval.max_chunks=2` 复放已记录的两块固定样例。
- `eval.episodes`（默认 1）在一个进程里连续跑多个回合，回合之间同时重置环境与原生服务器；`eval.episodes=2` 可核对重置后首块是否与首回合 chunk 0 一致。
- `eval.init_state_index` 选择该任务第几个 LIBERO 初态，入口会换算成 LIBERO 全局 reset state id。
- `configs/libero_10_eval.yaml` 固定样例协议：LIBERO-10 task 0、seed 100、`reset_seed: 100`、`num_steps_wait: 5`、`reset_gripper_open: false`、128 x 128 相机、进程内单模拟器与 520 步视界（RLinf 的 LIBERO-10 评测视界）。
- 运行把 `report.json` 写入 `eval.output_dir`，逐回合记录初态观测摘要、原生动作块摘要、可执行控制量摘要、首关键帧摘要、KV 更新帧数、终止原因与耗时，并给出 `summary`、worker 版本与 `worker_memory`（torch_npu 分配/预留峰值及 worker 的 VmHWM/VmRSS）。

### 昇腾设备路径

`lingbotva.device_profile: ascend` 在构建原生服务器前安装 `lingbot_va/ascend/` 中的补丁：冻结权重常驻、常量输入缓存与 NPU RoPE。补丁来自 Huawei 的 vLLM-Omni LingBot-VA 移植（CANN 9.3 / torch_npu 2.13），不改权重与扩散数学。其他加速器可设 `model.lingbotva.device_profile=none` 直接运行上游代码。

## 验证结果

环境：昇腾 950DT、CANN 9.3、`ASCEND_RT_VISIBLE_DEVICES=1`（NPU 1）。

- 离线契约测试 `pytest -q models/lingbot_va/tests`：15 passed，覆盖注册、观测方向、动作选择顺序、分块状态流转、拒绝路径（含错误动作维度）与 worker 帧协议，不加载权重。
- 固定样例：经 `scripts/eval_libero.py` 与 RLinf `LiberoEnv`，每个初态执行两块。参考为同宿主渲染器下用相同 reset seed 与逐帧观测调用未修改的上游 `VA_Server.infer`：

| 样例（LIBERO-10 task 0，seed 100） | 原生动作块 0，(7,4,4) | 原生动作块 1，(7,4,4) | 执行控制量，(28,7) |
|---|---|---|---|
| `init_state_index=0` | `4e5c61b3d89ec7515a1e3336ce8e8703fb533d20f80d4d9773f6b88577f88f1d` | `d35f174cfa6c97080671c322b1b7170b6c9c2fe1f3b9c5b51fb76198f6b55b08` | `dfadfb6d39ecacf7c2a3b6abce7f8fbcce454fb8bd3f9004bb285efe1418b215` |
| `init_state_index=1` | `fde4594190e27505825d509a76096f047c52acbe0a3806998659dff33577b914` | `dfce1e7bc5c9397619a773eb24ae3939b462d9cd83c4a35bdb6fd2d1a40a5be2` | `d072db258ab384229d57725d3514845c8a245d0028be356ac014f4bfe5b3d8f9` |

每个初态的两块原生动作、两段控制量切片与合并的 28 步控制序列都与参考逐位一致。首次运行计时：首个 `predict_action_batch` 调用 37.6 s（worker 启动含 20.6 s 模型加载，随后 prompt 编码与 chunk 0），之后每块 5.5-5.6 s。

同一固定初态的整回合闭环（`eval.max_chunks=null`）：标准 520 步视界下 `init_state_index=0` 在 278 步（18 块）成功，`init_state_index=1` 在 247 步（16 块）成功。260 步先导跑中每个初态用 `eval.episodes=2`，同一进程内重复同一初态时全部摘要逐字节相同：`init_state_index=0` 两次各 17/17 块一致（260 步视界下未成功），`init_state_index=1` 两次成功回合各 16/16 块一致，初态观测也相同。`worker_memory` 峰值：NPU `max_memory_allocated` 35,178,131,968 B（32.76 GiB）、`max_memory_reserved` 35,758,538,752 B（33.30 GiB），主机 `VmHWM` 11.85 GB；稳态 16 步控制块推理 5.2-5.8 s。

腕部相机观测来自宿主的软件 OpenGL 渲染器。换宿主时，经过第一个控制步之后的关键帧可能与异地录制的参考在少量像素上相差不超过 2/255，足以改变下一块。固定样例摘要应与同宿主渲染器录制的参考比对，或用同一批观测帧的原生运行对照。

## 已知限制

- 仅支持评测。SFT、RL 重放与 logprob 均未实现。
- 每个进程一个环境：原生服务器只有一份 KV cache 和一个帧计数。
- 固定样例配置使用进程内模拟器（`use_subproc_vector_env: false`）。
- `scripts/eval_libero.py` 替代 LingBot-VA 的通用评测 worker，不支持视频录制、日志后端或部分块重放。
