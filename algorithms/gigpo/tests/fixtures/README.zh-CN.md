# ALFWorld 离线 CPU 回归样本

[English](README.md) | [简体中文](README.zh-CN.md)

`alfworld_success.json` 保存两个任务、四个成功 TextWorld episode 的 18 条动作记录。这些动作来自数据集 walkthrough，由原版 ALFWorld 环境实际执行，用于离线 CPU 回归测试。

样本采用锁定版本的 [GiGPO 环境源码](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8)、ALFWorld `0.4.2` 与 `json_2.1.1` 数据集录制。文件仅重命名了 `group`、`gamefile` 和 `episode` 标识，原始观测、响应、动作、奖励、`done`/`won` 信号及行顺序均保持原样。离线 CPU 测试采用显式可逆字节编码处理文本，不依赖预训练 tokenizer。

JSON 来源元数据保留原始轨迹文件摘要，样本随项目按 [Apache-2.0 许可证](../../LICENSE) 发布。如需使用自行录制的样本，设置 `GIGPO_SUCCESS_ARTIFACT` 指向包含 `summary.json` 和 `trajectories.jsonl` 的目录即可。

上游 ALFWorld 的 MIT 版权与许可声明保留在 [NOTICE](NOTICE)。
