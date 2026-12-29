# 自由文本 rollout 接口

[English](FREE_FORM_RUNTIME.md) | [简体中文](FREE_FORM_RUNTIME.zh-CN.md)

本页介绍 ALFWorld rollout adapter 所用的 Hugging Face 采样基础接口。自定义环境 adapter 可直接调用 `FreeFormCausalPolicy` 完成采样；完整 ALFWorld 环境准备、启动命令与验证结果见 [运行指南](RUNTIME.zh-CN.md)。

从 `gigpo.runtime.free_form` 导入 `FreeFormCausalPolicy`，实例化 `FreeFormCausalPolicy(model, tokenizer, use_chat_template=False)` 后调用 `respond(prompt, seed=..., max_new_tokens=...)`，返回字典包含以下字段：

| 字段 | 含义 |
|---|---|
| `prompt_text`、`prompt_token_ids` | 格式化后的 prompt 文本及对应 token ID |
| `response_text`、`response_token_ids` | 生成文本及对应 token ID |
| `response_mask` | 标记生成 token 的布尔 mask |
| `rollout_logprobs` | 采样分布下各生成 token 的行为 logprob |
| `sequence_end`、`generation_mode` | 模型 EOS 标记与采样模式 |

自定义环境 adapter 负责提供 group 与 episode ID、动作前的原始 Anchor 观测、奖励事件、episode manifest 与策略版本元数据。将 GiGPO 数值字段写入 RLinf 的 `extra_fields_train` 路径，确保字段在 batch 切分后保持对齐，并要求 Actor 按同一采样分布重算概率。

ALFWorld 方案在 `gigpo.runtime.online.AlfworldFreeFormPolicy` 中封装了上述接口；合法动作约束模式使用 `gigpo.runtime.online.ConstrainedCausalPolicy` 及配套的 Actor token 支撑集统计。
