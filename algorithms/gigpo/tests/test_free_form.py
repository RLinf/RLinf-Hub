# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the free-form HF rollout policy."""

import unittest
from types import SimpleNamespace

import torch
from gigpo.runtime.free_form import FreeFormCausalPolicy


class Tokenizer:
    eos_token_id = 9
    pad_token_id = 9

    def encode(self, text, add_special_tokens=False):
        return [1, 2] if text == "prompt" else [3]

    def decode(self, ids, **kwargs):
        return "generated"


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.called = None

    def generate(self, **kwargs):
        self.called = kwargs
        return SimpleNamespace(
            sequences=torch.tensor([[1, 2, 3, 9]]),
            scores=[
                torch.tensor([[0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
                torch.zeros((1, 10)),
            ],
        )


class FreeFormTests(unittest.TestCase):
    def test_free_form_preserves_tokens_and_has_no_constraint_argument(self):
        model = Model()
        row = FreeFormCausalPolicy(model, Tokenizer()).respond("prompt")
        self.assertEqual(row["response_token_ids"], [3, 9])
        self.assertEqual(row["response_mask"], [True, True])
        self.assertEqual(row["generation_mode"], "free_form")
        self.assertNotIn("prefix_allowed_tokens_fn", model.called)
        self.assertEqual(
            (model.called["temperature"], model.called["top_k"], model.called["top_p"]),
            (1.0, 0, 1.0),
        )


if __name__ == "__main__":
    unittest.main()
