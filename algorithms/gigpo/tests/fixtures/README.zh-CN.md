# ALFWorld 真实 CPU 回归数据

[English](README.md) | [简体中文](README.zh-CN.md)

alfworld_success.json 包含两个任务、四个成功 TextWorld episode 的 18 条动作记录。动作来自数据集 walkthrough，由原版 ALFWorld 环境实际执行；这些记录用于回归测试，不代表学习策略的成绩。

数据使用固定的 [GiGPO 环境源码](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8)、ALFWorld 0.4.2 和 json_2.1.1 数据集。仅替换 group、gamefile 和 episode 标识，原始观察、响应、动作、奖励、done/won 及行顺序均保持。CPU 测试使用明确标注的可逆字节编码，不把它当成预训练模型的 tokenizer。

JSON 来源信息保留原始轨迹文件摘要。该 fixture 按项目 [Apache-2.0 许可证](../../LICENSE) 发布。也可设置 GIGPO_SUCCESS_ARTIFACT，使用自行保存的 summary.json 和 trajectories.jsonl 目录。

上游 ALFWorld 的 MIT 版权与许可声明保留在 [NOTICE](NOTICE)。
