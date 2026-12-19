# GiGPO

[English](README.md) | [简体中文](README.zh-CN.md)

本项目将 Group-in-Group Policy Optimization（GiGPO）接入 RLinf，用于 ALFWorld 训练。训练使用 RLinf 的动态 advantage hook 和原生 FSDP2 Actor，并通过 ALFWorld/Hugging Face rollout adapter 采样。支持的 RLinf 源码版本为 `db0a529cefa2e2423d9f08adc0f52751750a02c2`。

## 安装

按[运行指南](RUNTIME.zh-CN.md)创建或激活兼容的 RLinf 环境，并准备参考仓库、模型权重和 ALFWorld 游戏。从 RLinf-Hub 根目录安装项目额外依赖：

```bash
python -m pip install -r algorithms/gigpo/requirements.txt
```

## 运行

完成[运行指南](RUNTIME.zh-CN.md)中的环境与资产准备后，在已分配的 GPU 上启动一次有界更新：

```bash
export PYTHONPATH="$RLINF_EXPECTED_ROOT:$PWD/algorithms/gigpo:$GIGPO_REFERENCE_ROOT:$GIGPO_REFERENCE_ROOT/agent_system/environments/env_package/alfworld:${PYTHONPATH:-}"
export RLINF_EXT_MODULE=gigpo.runtime
export GIGPO_OUTPUT_DIR="$GIGPO_WORKSPACE/native-run"
python -m gigpo.scripts.native_alfworld --config algorithms/gigpo/configs/native_alfworld.yaml
```

运行指南还说明扩展注册、配置检查、输出证据、checkpoint 复用和原生 GRPO 对照。

## 验证

在 RLinf-Hub 根目录按[运行指南](RUNTIME.zh-CN.md)设置好 `PYTHONPATH` 后，运行 CPU 接口、数学一致性和数据传输测试：

完整测试还需要仅用于测试的 TensorDict 依赖，以及加入 PYTHONPATH 的固定版本参考仓库。安装前检查 dry-run 计划，不替换已有 Torch 构建。强制 parity 模式在源码或参考依赖缺失时失败；未设置该开关时，离线测试允许跳过可选参考检查。

```bash
python -m pip freeze > dependencies-before-tests.txt
python -m pip install --dry-run -r algorithms/gigpo/requirements-test.txt
```

检查本次测试依赖的 dry-run 计划。若它要求替换已有 Torch 构建，先解决冲突；确认兼容后安装并测试：

```bash
python -m pip install -r algorithms/gigpo/requirements-test.txt
GIGPO_REQUIRE_REFERENCE_PARITY=1 python -m pytest -q algorithms/gigpo/tests algorithms/gigpo/integration_tests
```

pytest 应无失败退出，强制参考检查应实际执行。单独检查跳过项。

单 A40 原生 smoke 已通过连续两次更新，包含真实 ALFWorld 成功与截断回报、有限非零梯度、参数变化、精确权重同步以及清理和重新初始化。Behavior/Actor logprob 最大误差为 `0.00007820`，低于 `0.0002`。实测配置和历史结果见[运行指南](RUNTIME.zh-CN.md)。支持布局为一个 Actor rank 和一个 HF rollout 实例，全新环境安装仍未验证。
