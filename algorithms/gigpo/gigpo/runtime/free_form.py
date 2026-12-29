# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Generation-independent rollout records and native free-form sampling."""

from __future__ import annotations

import math
from typing import Any

import torch

from .config import DEFAULT_MAX_NEW_TOKENS
from .seeds import isolated_torch_rng
from .validation import require as _require


class FreeFormCausalPolicy:
    """Use the model's native distribution and preserve the generated TokenRows."""

    def __init__(self, model: Any, tokenizer: Any, *, use_chat_template: bool = False):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.use_chat_template = use_chat_template

    def respond(
        self,
        prompt: str,
        *,
        seed: int = 0,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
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
        inputs = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with isolated_torch_rng(seed, device), torch.inference_mode():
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
