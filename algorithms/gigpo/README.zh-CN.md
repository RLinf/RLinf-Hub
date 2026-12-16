# RLinf GiGPO 扩展

[English](README.md) | [简体中文](README.zh-CN.md)

GiGPO 为 RLinf 提供 episode 和 step 两级信用分配，包含 CPU 数学模块，以及使用自由文本生成和原生 FSDP2 的 ALFWorld 有界训练入口。运行时已在 RLinf `db0a529cefa2e2423d9f08adc0f52751750a02c2` 上验证，通过 `RLINF_EXT_MODULE` 注册 `adv_type: gigpo`。

论文为 Lang Feng、Zhenghai Xue、Tingcong Liu 和 Bo An 于 2025 年发表的 [Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978)。[参考实现](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8) 固定为 `20bd331bdbc9026a5668e11362178e10ab7400c8`。

## 安装与使用

纯数学检查需要已安装 PyTorch 的 Python 环境。在 RLinf-Hub 仓库根目录执行：

```bash
python -m pip install -r algorithms/gigpo/requirements.txt
PYTHONPATH=algorithms/gigpo python -c "from gigpo_math import GiGPOConfig, compute_gigpo; print(GiGPOConfig(), callable(compute_gigpo))"
```

命令输出默认配置和 `True`。数学默认值为 `gamma=1.0`、`mean_norm`、epsilon `1e-6` 和 step weight `1.0`，见 [configs/gigpo_math.yaml](configs/gigpo_math.yaml)。纯数学依赖文件记录的历史审计基线为 `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`。

训练请按[运行指南](RUNTIME.zh-CN.md)依次准备固定版本 RLinf 环境、安装额外依赖、选择权重和游戏、注册扩展，再执行单次 GPU 更新。指南还包括 GRPO 对照、checkpoint 输出、指标和报错处理。自备环境的应用可使用[自由文本接口](FREE_FORM_RUNTIME.zh-CN.md)。

## 验证范围

在 Hub 根目录运行以下 CPU 测试：

```bash
PYTHONPATH=algorithms/gigpo python -m unittest tests.test_contract tests.test_golden_cases tests.test_cpu_execution tests.test_package_import -v
```

该命令报告 11 个测试。完整运行时与源码一致性检查需要[运行指南](RUNTIME.zh-CN.md#验证)中的环境和固定参考仓库。仓库包含记录了四个成功 episode 的 ALFWorld fixture；缺少参考仓库可能导致源码一致性用例跳过，应检查测试汇总。

保留的 WP2 基线通过 181 个 CPU 与真实产物测试，零跳过。单卡、双卡 FSDP2 有界实验验证了真实回报、梯度、参数更新和同步评估；具体结果见[实测记录](RUNTIME.zh-CN.md#实测记录)。尚未证明任务成功率提升或论文级 benchmark 结果。

数学模块保留固定实现中按 turn row 统计 episode 的权重，与论文 Eq. 3 的等 trajectory 权重有差异。模块支持 `mean_norm`、`mean_std_norm`、prompt group 内动作前原始 Anchor 的精确分组，以及 response mask。Float32 `mean_std_norm` 遇到接近 float32 上限的 outcome 可能溢出。ALFWorld 入口使用固定 microbatch、显式 episode 上限和 `10 × won` step reward，暂不支持 packing、动态 batch 和跨 rank 负载平衡。

## 引用

```bibtex
@article{feng2025group,
  title={Group-in-Group Policy Optimization for LLM Agent Training},
  author={Feng, Lang and Xue, Zhenghai and Liu, Tingcong and An, Bo},
  journal={arXiv preprint arXiv:2505.10978},
  year={2025}
}
```

## 许可证

本贡献使用 [Apache License 2.0](LICENSE)。
