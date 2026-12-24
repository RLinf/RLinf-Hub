# Free-Form Rollout Interface

[English](FREE_FORM_RUNTIME.md) | [简体中文](FREE_FORM_RUNTIME.zh-CN.md)

This page documents the Hugging Face sampling primitive used by the ALFWorld rollout adapter. Use `FreeFormCausalPolicy` inside custom environment adapters; full ALFWorld training setup, launch commands, and verification results live in [RUNTIME.md](RUNTIME.md).

Import `FreeFormCausalPolicy` from `gigpo.runtime.free_form`, instantiate `FreeFormCausalPolicy(model, tokenizer, use_chat_template=False)`, and call `respond(prompt, seed=..., max_new_tokens=...)`. Each returned dictionary contains:

| Field | Meaning |
|---|---|
| `prompt_text`, `prompt_token_ids` | Formatted prompt text and exact prompt token IDs |
| `response_text`, `response_token_ids` | Generated text and exact response token IDs |
| `response_mask` | Boolean mask marking generated response tokens |
| `rollout_logprobs` | Behavior logprobs for each generated token under the sampling distribution |
| `sequence_end`, `generation_mode` | Model EOS flag and generation mode |

Custom environment adapters supply group and episode IDs, raw pre-action Anchor observations, reward events, episode manifests, and policy-version metadata. Place GiGPO numeric fields on RLinf's `extra_fields_train` path so they stay aligned across batch splits, and recompute Actor probabilities under the same sampling distribution.

The ALFWorld recipe wraps this primitive in `gigpo.runtime.online.AlfworldFreeFormPolicy`, while constrained-action runs use `gigpo.runtime.online.ConstrainedCausalPolicy` with matching Actor token-support statistics.
