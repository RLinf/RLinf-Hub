# Free-form rollout interface

[English](FREE_FORM_RUNTIME.md) | [简体中文](FREE_FORM_RUNTIME.zh-CN.md)

This page documents the HF sampler used by the ALFWorld rollout adapter. It is a sampling primitive for custom environment adapters; it does not provide an end-to-end trainer. Setup, registration, launch commands, and verification results are in [RUNTIME.md](RUNTIME.md).

Create `FreeFormCausalPolicy(model, tokenizer, use_chat_template=False)` and call `respond(prompt, seed=..., max_new_tokens=...)`. The returned row contains:

| Fields | Meaning |
|---|---|
| `prompt_text`, `prompt_token_ids` | Formatted prompt and its actual token IDs |
| `response_text`, `response_token_ids` | Generated response and its actual token IDs |
| `response_mask` | Boolean mask for generated response tokens |
| `rollout_logprobs` | Behavior logprobs for the generated tokens |
| `sequence_end`, `generation_mode` | EOS observation and sampling mode |

The environment adapter owns group and episode IDs, the raw pre-action Anchor, reward events, the episode manifest, and policy-version metadata. It must transport the GiGPO numeric fields through RLinf's `extra_fields_train` path. Recompute Actor probabilities under the same sampling distribution.

The ALFWorld recipe wraps this sampler in `AlfworldFreeFormPolicy`; the constrained-action control uses a separate sampling distribution and matching Actor statistics. See the supported entry points and limits in [RUNTIME.md](RUNTIME.md).
