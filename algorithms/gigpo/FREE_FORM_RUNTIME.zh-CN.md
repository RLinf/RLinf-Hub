# 自由文本 rollout 接口

[English](FREE_FORM_RUNTIME.md) | [简体中文](FREE_FORM_RUNTIME.zh-CN.md)

自备环境的应用可用此接口提交轨迹。安装、注册、ALFWorld 启动命令和实测结果见[运行指南](RUNTIME.zh-CN.md)。

`gigpo_runtime.free_form.FreeFormCausalPolicy` 提供原生自由文本采样。`make_policy(None, model, tokenizer)` 选择该策略，`token_rows()` 在轨迹进入 adapter 前校验每行。必需字段见 [configs/gigpo_free_form.yaml](configs/gigpo_free_form.yaml)：

| 字段 | 含义 |
|---|---|
| `prompt_token_ids`, `response_token_ids`, `response_mask` | 实际 token 与有效响应位置 |
| `prompt_group_id`, `episode_id`, `turn_id` | 分组成员与动作顺序 |
| `anchor` | 动作前原始观察 |
| `reward` | 环境实测 reward |

Rollout owner 还需提供行为 logprob、序列边界和可信 episode manifest。保留模型实际采样的无效响应，由环境判定；Actor 在相同自由文本分布下重算概率。

ALFWorld 受约束对照需显式调用 `make_policy("constrained", ...)`，并使用合法命令分布下的 Actor 统计，不能与自由文本目标混用概率。两种模式共享 GiGPO 数学和 episode、Anchor 元数据规则。
