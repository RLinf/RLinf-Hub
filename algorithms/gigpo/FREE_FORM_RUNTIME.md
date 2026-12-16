# Free-form rollout interface

[English](FREE_FORM_RUNTIME.md) | [简体中文](FREE_FORM_RUNTIME.zh-CN.md)

Use this interface to supply trajectories from your own environment. Installation, registration, ALFWorld launch commands and recorded results are in [RUNTIME.md](RUNTIME.md).

`gigpo_runtime.free_form.FreeFormCausalPolicy` provides native free-form sampling. `make_policy(None, model, tokenizer)` selects it; `token_rows()` validates rows before they reach the trajectory adapter. The required fields are listed in [configs/gigpo_free_form.yaml](configs/gigpo_free_form.yaml):

| Fields | Meaning |
|---|---|
| `prompt_token_ids`, `response_token_ids`, `response_mask` | Actual tokens and valid response positions |
| `prompt_group_id`, `episode_id`, `turn_id` | Group membership and action order |
| `anchor` | Raw observation before the action |
| `reward` | Observed environment reward |

The rollout owner also supplies behavior logprobs, sequence boundaries and the trusted episode manifest. Keep invalid model responses as the actual sampled rows and let the environment classify them. Recompute Actor probabilities under the same free-form distribution.

For the explicit ALFWorld constrained control, use `make_policy("constrained", ...)` with its legal-command Actor statistics. Its probabilities cannot be mixed with the free-form objective. Both modes use the same GiGPO math and episode/Anchor metadata rules.
