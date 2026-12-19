# 自由文本 rollout 接口

[English](FREE_FORM_RUNTIME.md) | [简体中文](FREE_FORM_RUNTIME.zh-CN.md)

本页说明 ALFWorld rollout adapter 使用的 HF sampler。自定义环境 adapter 可以调用这个采样接口；这里不提供端到端训练器。环境准备、注册、启动命令和验证结果见[运行指南](RUNTIME.zh-CN.md)。

创建 `FreeFormCausalPolicy(model, tokenizer, use_chat_template=False)`，再调用 `respond(prompt, seed=..., max_new_tokens=...)`。返回记录包含：

| 字段 | 含义 |
|---|---|
| `prompt_text`、`prompt_token_ids` | 格式化后的 prompt 及实际 token ID |
| `response_text`、`response_token_ids` | 生成文本及实际 token ID |
| `response_mask` | 生成 token 的布尔 mask |
| `rollout_logprobs` | 采样分布下各生成 token 的行为 logprob |
| `sequence_end`、`generation_mode` | EOS 观测结果与采样模式 |

环境 adapter 负责提供 group 和 episode ID、动作前的原始 Anchor、reward 事件、episode manifest 和 policy version metadata。它还要将 GiGPO 数值字段放入 RLinf 的 `extra_fields_train` 路径，保证字段随训练 batch 对齐。Actor 必须按同一采样分布重算概率。

ALFWorld recipe 会在 `AlfworldFreeFormPolicy` 中使用该 sampler；受约束动作对照使用独立的采样分布和匹配的 Actor 统计。支持的入口和限制见[运行指南](RUNTIME.zh-CN.md)。
