# 在 RLinf 上用 LIBERO 训练 Fast-RUA-4B

[English](README.md) | [简体中文](README.zh-CN.md)

这份配方用 LIBERO 的任务成败训练 [Fast-RUA](https://github.com/roboterax/Fast-RUA) 规划器。离线测试已通过，公开包还没跑过端到端训练。

## 支持范围

- **RLinf 版本**：历史 GPU 运行使用 [806a80a57902ef9cd1a00e63d84a02912c6a96b3](https://github.com/RLinf/RLinf/commit/806a80a57902ef9cd1a00e63d84a02912c6a96b3)，ROCm 环境包含 PyTorch 2.12、Transformers 5.8.1 和 SGLang 0.5.19。全新安装的兼容性待验证。
- **上游依赖**：按 [Fast-RUA 公开入口](https://github.com/roboterax/Fast-RUA/blob/76cde4285fe89b47512dc12028fde914704b1dfa/examples/eval/eval_libero.sh) 调用 LIBERO。需自备可信的 Fast-RUA-4B-SFT 权重、Qwen3.5 处理器与对话模板。权重版本和提示词尚未与历史训练逐项核对。
- **接入方式**：单机入口直接启动智能体和训练进程，沿用 RLinf 内置的 Qwen 支持和 GRPO，无需设置 `RLINF_EXT_MODULE`。工具由 Fast-RUA 执行，LIBERO 判成功得 1，失败得 0，缺判定则整组丢弃。
- **限制**：不含权重导出、评测、真机控制和跨节点路由。历史运行用过不同的启动器和 [RLinf#2126](https://github.com/RLinf/RLinf/pull/2126) 讨论的视觉投影替代实现。此包不改 RLinf 和 Transformers。

## 目录结构

- `configs/grpo.yaml`：更新三步，每步 32 组，每组 8 条；单条最多 30 轮，上下文上限 65,536 个 token。
- `fast_rua/`：初态生成、训练入口、参数采样、会话适配、提示词渲染和仿真服务。
- `tests/test_recipe.py`：离线测试。

## 安装

在支持的平台上，先到上述版本的 RLinf 仓库运行：

```bash
bash requirements/install.sh agentic --engine sglang
```

激活训练环境，确认 PyTorch、SGLang、`sglang-router`、`torch_memory_saver`、Ray 和 Qwen3.5 支持相互兼容。该安装命令在 ROCm 上尚未复验。回到 Hub 根目录运行：

```bash
cd envs/fast_rua
python -m pip install -r requirements.txt
python -m pip check
```

按 [Fast-RUA 安装说明](https://github.com/roboterax/Fast-RUA/tree/76cde4285fe89b47512dc12028fde914704b1dfa/harness/scripts/setup) 分开准备工具运行环境和 LIBERO 解释器，安装仿真资产与 EGL 库。另行取得 SAM3 权重并启动兼容服务。模型生成的工具会执行代码，仿真环境应隔离、可销毁，不带凭据也不连接真机。

## 使用方式

在同一主机、同一网络命名空间打开两个终端，工作目录均为 `envs/fast_rua`。在工具环境导出 `FAST_RUA_ROOT`（Fast-RUA 仓库绝对路径）、`RUA_HARNESS_LIBERO_PYTHON`（仿真解释器）和 `SAM3_URL`（服务地址）。按需设置 `RUA_HARNESS_LIBERO_ENV` 和 `RUA_HARNESS_EGL_DEVICE`。

```bash
export PYTHONPATH="$FAST_RUA_ROOT/harness/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
python -m rua_harness.benches.run --help
python -m fast_rua.episode
```

在训练环境导出 `RUA_MODEL`（权重目录绝对路径），为训练和采样分配互不重叠的设备，为 SAM3 单独留卡。输出目录须在仓库外，启动前不能已存在。确保所有 Ray 进程能读取这些变量。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RUA_ACTORS=4-7 RUA_ROLLOUTS=0-1
export RUA_OUTPUT="$HOME/fast-rua-$(date +%s)"
python -m fast_rua.train --cfg job --resolve
python -m fast_rua.train
```

预留本机端口 18790–18792。训练结束后停止仿真服务。服务会删除单条轨迹的临时记录，训练进程在 `RUA_OUTPUT` 保留初态清单与诊断文件。

## 验证与结果

只跑 CPU 测试时，在独立环境安装 `pytest` 和 `omegaconf`，进入配方目录执行：

```bash
python -B -m pytest -q -p no:cacheprovider tests
```

本地 5 项通过，覆盖 1,400 个训练初态（trial 0–34）的顺序、OmegaConf 插值、队列深度、工具解析、增量渲染、命令与判定读取。未运行 Hydra 组合或 Ray。

实机复测时，检查 `updates.*.jsonl` 中每步四个 rank 是否各消费八组、参数采样值是否有限且有变化。将 TensorBoard 中的梯度范数和同步版本与 `versions.*.jsonl` 对照，后者记录各进程首次见到每个版本的生成响应。梯度范数应为有限正数，版本 1、2 应有生成；最后一次同步后可能没有生成窗口。优化器按 60 步配置，默认三步结束，尚未到第五步保存点。

历史原生调度复测看到版本 1–3 的生成响应。历史权重来自另一次固定顺序训练，单独做过留出集评测。两次都没用本包。较长训练曾发生 GPU 访存故障，长期稳定性仍待验证。
