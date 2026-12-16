# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Generation-independent rollout records and native free-form sampling."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from gigpo_math import ContractError


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


class FreeFormCausalPolicy:
    """Use the model's native distribution and preserve the generated TokenRows."""

    def __init__(self, model: Any, tokenizer: Any, *, use_chat_template: bool = False):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.use_chat_template = use_chat_template

    def respond(
        self, prompt: str, *, seed: int = 0, max_new_tokens: int = 128
    ) -> dict[str, Any]:
        _require(isinstance(prompt, str), "prompt must be text")
        _require(
            type(max_new_tokens) is int and max_new_tokens > 0,
            "max_new_tokens must be positive",
        )
        tokenizer = self.tokenizer
        if self.use_chat_template:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if hasattr(self.model, "config"):
            from .online import context_window

            _require(
                len(prompt_ids) + max_new_tokens <= context_window(self.model.config),
                "prompt and response budget exceed checkpoint context",
            )
        _require(prompt_ids, "prompt tokenization is empty")
        device = next(self.model.parameters()).device
        torch.manual_seed(seed)
        inputs = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            generated = self.model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
                return_dict_in_generate=True,
                output_scores=True,
                eos_token_id=getattr(tokenizer, "eos_token_id", None),
                pad_token_id=getattr(tokenizer, "pad_token_id", None),
            )
        response = generated.sequences[0, len(prompt_ids) :].tolist()
        _require(response, "free-form generation returned no response tokens")
        logprobs = []
        for score, token in zip(generated.scores, response):
            value = torch.log_softmax(score[0].float(), dim=-1)[token]
            logprobs.append(float(value))
        _require(
            len(logprobs) == len(response) and all(math.isfinite(x) for x in logprobs),
            "invalid behavior-policy logprobs",
        )
        text = tokenizer.decode(
            response, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        return {
            "prompt_text": prompt,
            "prompt_token_ids": prompt_ids,
            "response_text": text,
            "response_token_ids": response,
            "response_mask": [True] * len(response),
            "rollout_logprobs": logprobs,
            "sequence_end": bool(
                response[-1] == getattr(tokenizer, "eos_token_id", -1)
            ),
            "model_generated": True,
            "generation_mode": "free_form",
        }


def token_rows(records: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate generic producer records without inspecting action semantics."""
    _require(isinstance(records, list) and records, "records must be nonempty")
    rows = []
    for record in records:
        _require(isinstance(record, Mapping), "trajectory record must be a mapping")
        required = (
            "prompt_token_ids",
            "response_token_ids",
            "response_mask",
            "prompt_group_id",
            "episode_id",
            "turn_id",
            "anchor",
            "reward",
        )
        _require(
            all(key in record for key in required),
            "incomplete generic trajectory record",
        )
        prompt = tuple(record["prompt_token_ids"])
        response = tuple(record["response_token_ids"])
        mask = tuple(record["response_mask"])
        _require(
            prompt and response and len(mask) == len(response),
            "token boundaries and response mask are inconsistent",
        )
        _require(
            all(type(x) is int and x >= 0 for x in prompt + response),
            "token ids must be nonnegative integers",
        )
        _require(all(type(x) is bool for x in mask), "response mask must be boolean")
        _require(
            type(record["turn_id"]) is int and type(record["episode_id"]) in (str, int),
            "episode and turn identities are required",
        )
        rows.append(
            dict(
                record,
                prompt_token_ids=prompt,
                response_token_ids=response,
                response_mask=mask,
            )
        )
    return rows


def make_policy(mode: str | None, model: Any, tokenizer: Any, **kwargs: Any) -> Any:
    """Select rollout strategy explicitly; free-form is the default reference mode."""
    selected = mode or "free_form"
    if selected == "free_form":
        return FreeFormCausalPolicy(model, tokenizer, **kwargs)
    if selected == "constrained":
        from .online import ConstrainedCausalPolicy

        return ConstrainedCausalPolicy(model, tokenizer, **kwargs)
    raise ContractError("unknown GiGPO rollout mode: " + str(selected))
