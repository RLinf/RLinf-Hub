# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Real causal-model online policy and event-owned ALFWorld rollouts."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from rlinf.data.schema.actor_batch import DynamicActorBatch
    from transformers import PretrainedConfig, PreTrainedTokenizerBase

import math

import torch

from gigpo.math import ContractError

from .config import DEFAULT_MAX_NEW_TOKENS
from .seeds import derive_seed, isolated_torch_rng


def context_window(config: PretrainedConfig) -> int:
    """Return the declared Qwen/GPT2 context without silently truncating input."""
    values = config.to_dict()
    context = values.get("max_position_embeddings")
    if context is None:
        context = values.get("n_positions")
    if type(context) is not int or context <= 0:
        raise ContractError("checkpoint must declare a positive context window")
    return context


def command_constraints(
    tokenizer: PreTrainedTokenizerBase, commands: Sequence[str]
) -> tuple[list[str], dict[tuple[int, ...], list[int]], list[list[int]]]:
    """All original admissible commands, except help (as in original prompt)."""
    actions = sorted({a for a in commands if a != "help"})
    if not actions:
        raise ContractError("environment supplied no actions")
    candidates = [
        tokenizer.encode(
            "<think></think><action>" + a + "</action>", add_special_tokens=False
        )
        + [tokenizer.eos_token_id]
        for a in actions
    ]
    tree = {}
    for tokens in candidates:
        for j, token in enumerate(tokens):
            tree.setdefault(tuple(tokens[:j]), set()).add(token)
    return actions, {k: sorted(v) for k, v in tree.items()}, candidates


class ConstrainedCausalPolicy:
    """Actual model.generate over a legal-command token trie, never an expert."""

    def __init__(self, model, tokenizer, use_chat_template=False):
        self.model, self.tokenizer = model.eval(), tokenizer
        self.use_chat_template = use_chat_template

    def respond(
        self, prompt: str, commands: Sequence[str], seed: int
    ) -> dict[str, Any]:
        tokenizer = self.tokenizer
        if self.use_chat_template:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        actions, tree, candidates = command_constraints(tokenizer, commands)
        context = context_window(self.model.config)
        if len(prompt_ids) + max(map(len, candidates)) > context:
            raise ContractError(
                "prompt exceeds checkpoint context; do not silently retokenize/truncate"
            )

        def allowed(batch_id: int, ids: torch.Tensor) -> list[int]:
            prefix = tuple(ids.tolist()[len(prompt_ids) :])
            if prefix not in tree:
                raise ContractError("generation left legal command trie")
            return tree[prefix]

        device = next(self.model.parameters()).device
        with isolated_torch_rng(seed, device), torch.inference_mode():
            generated = self.model.generate(
                input_ids=torch.tensor([prompt_ids], dtype=torch.long, device=device),
                attention_mask=torch.ones(
                    (1, len(prompt_ids)), dtype=torch.long, device=device
                ),
                prefix_allowed_tokens_fn=allowed,
                max_new_tokens=max(map(len, candidates)),
                do_sample=True,
                temperature=1.0,
                repetition_penalty=1.0,
                top_k=0,
                top_p=1.0,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
        response = generated.sequences[0, len(prompt_ids) :].tolist()
        if response not in candidates:
            raise ContractError("model output is not a complete legal response")
        logprobs = [
            float(torch.log_softmax(score[0].float(), dim=-1)[token])
            for score, token in zip(generated.scores, response)
        ]
        if len(logprobs) != len(response) or not all(
            math.isfinite(x) for x in logprobs
        ):
            raise ContractError("invalid actual rollout logprobs")
        text = tokenizer.decode(
            response, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if tokenizer.encode(text, add_special_tokens=False) != response:
            raise ContractError("model response cannot be independently round-tripped")
        return {
            "prompt_text": prompt,
            "prompt_token_ids": prompt_ids,
            "response_token_ids": response,
            "response_text": text,
            "rollout_logprobs": logprobs,
            "sequence_end": response[-1] == tokenizer.eos_token_id,
            "allowed_token_ids": [
                tree[tuple(response[:j])] for j in range(len(response))
            ],
            "candidate_actions": actions,
            "environment_admissible_commands": list(commands),
            "model_generated": True,
        }


class AlfworldFreeFormPolicy:
    """Generate freely; project actions with the pinned original ALFWorld parser."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        use_chat_template=True,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    ):
        from .free_form import FreeFormCausalPolicy

        self.policy = FreeFormCausalPolicy(
            model, tokenizer, use_chat_template=use_chat_template
        )
        self.max_new_tokens = max_new_tokens

    def respond(
        self, prompt: str, commands: Sequence[str], seed: int
    ) -> dict[str, Any]:
        result = self.policy.respond(
            prompt, seed=seed, max_new_tokens=self.max_new_tokens
        )
        result["environment_admissible_commands"] = list(commands)
        return result


class AlfworldRolloutOwner:
    """Predeclare members/cap, collect every live action, independently seal ledger."""

    def __init__(
        self, manager, policy, group, episode_ids, rollout_step_cap, seed_offset=0
    ):
        if len(episode_ids) < 2 or len(set(episode_ids)) != len(episode_ids):
            raise ContractError(
                "unique full prompt-group roster is required before reset"
            )
        if type(rollout_step_cap) is not int or rollout_step_cap <= 0:
            raise ContractError("explicit bounded rollout window required")
        self.manager, self.policy, self.group = manager, policy, group
        self.episode_ids = tuple(episode_ids)
        if type(seed_offset) is not int:
            raise ContractError("seed_offset must be an integer")
        self.seed_offset = seed_offset
        self.cap = rollout_step_cap
        self.records = []
        self.manifest = []

    def collect(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        obs, infos = self.manager.reset({})
        n = len(self.episode_ids)
        if len(obs["anchor"]) != n:
            raise ContractError("environment batch and registered roster differ")
        active = [True] * n
        counts = [0] * n
        totals = [0.0] * n
        codes = [None] * n
        for info in infos:
            if info.get("extra.gamefile") != self.group:
                raise ContractError("reset task identity differs")
        for turn in range(self.cap):
            generated = []
            responses = []
            model_seeds = []
            for i in range(n):
                if not active[i]:
                    generated.append(None)
                    responses.append("<think></think><action>look</action>")
                    model_seeds.append(None)
                    continue
                if obs["anchor"][i] != infos[i]["observation_text"]:
                    raise ContractError("pre-action raw Anchor mismatch")
                identity = self.episode_ids[i]
                model_seed = derive_seed(self.seed_offset, "model", identity, turn)
                result = self.policy.respond(
                    obs["text"][i],
                    self.manager.envs.get_admissible_commands[i],
                    seed=model_seed,
                )
                generated.append(result)
                responses.append(result["response_text"])
                model_seeds.append(model_seed)
            nxt, rewards, dones, next_infos = self.manager.step(responses)
            for i, identity in enumerate(self.episode_ids):
                if not active[i]:
                    continue
                info = next_infos[i]
                won, done = bool(info["won"]), bool(dones[i])
                reward = float(rewards[i])
                if (
                    reward != 10.0 * float(won)
                    or nxt["anchor"][i] != info["observation_text"]
                ):
                    raise ContractError("original reward/next Anchor changed")
                if info.get("extra.gamefile") != self.group:
                    raise ContractError("task metadata changed")
                response = generated[i]
                from agent_system.environments.env_package.alfworld import (
                    alfworld_projection,
                )

                projected, valid = alfworld_projection(
                    [response["response_text"]],
                    [response["environment_admissible_commands"]],
                )
                action = projected[0]
                if bool(valid[0]) != bool(info["is_action_valid"]):
                    raise ContractError(
                        "action projection differs from environment manager"
                    )
                response_format_valid = bool(valid[0])
                environment_action_valid = bool(info["is_action_valid"])
                action_admissible = (
                    bool(action)
                    and action in response["environment_admissible_commands"]
                )
                row = {
                    "group": self.group,
                    "episode": identity,
                    "turn": turn,
                    "raw_observation": obs["anchor"][i],
                    "anchor": obs["anchor"][i],
                    "prompt_text": obs["text"][i],
                    "action": action,
                    "reward": reward,
                    "is_action_valid": environment_action_valid,
                    "response_format_valid": response_format_valid,
                    "environment_action_valid": environment_action_valid,
                    "action_admissible": action_admissible,
                    "environment_action": response["response_text"],
                    "sampling_seed": model_seeds[i],
                    "sampling_seed_identity": ["model", identity, turn],
                    "done": done,
                    "won": won,
                    "gamefile": info["extra.gamefile"],
                    "next_raw_observation": nxt["anchor"][i],
                    "next_anchor": nxt["anchor"][i],
                    "admissible_commands": response["environment_admissible_commands"],
                    **response,
                }
                self.records.append(row)
                counts[i] += 1
                totals[i] += reward
                if won:
                    if not done:
                        raise ContractError("won without done")
                    codes[i] = 1
                elif turn + 1 == self.cap:
                    codes[i] = 3  # explicit window closure; never claim natural failure
                elif done:
                    raise ContractError("ambiguous early done; no fabricated failure")
                if codes[i] is not None:
                    active[i] = False
            obs, infos = nxt, next_infos
            if not any(active):
                break
        if any(active):
            raise ContractError("unclosed group")
        self.manifest = [
            {
                "group": self.group,
                "episode": identity,
                "turns": counts[i],
                "outcome": totals[i],
                "termination_code": codes[i],
                "rollout_step_cap": self.cap,
            }
            for i, identity in enumerate(self.episode_ids)
        ]
        return self.records, self.manifest


def constrained_token_statistics(
    logits: torch.Tensor,
    batch: DynamicActorBatch,
    constraints: Sequence[Sequence[Sequence[int]]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher-forced actor statistics under the SAME sampling distribution.

    Token at absolute j is predicted by logits[j-1]. No shift of the stored
    response mask or advantages. Padding remains differentiable zero.
    """
    lp = logits.float().sum(dim=-1) * 0.0
    entropy = lp.clone()
    for i in range(logits.shape[0]):
        if not bool(batch["response_mask"][i].any()):
            continue
        p = int(batch["prompt_lengths"][i])
        r = int(batch["response_lengths"][i])
        choices = constraints[int(batch["extra:constraint_id"][i])]
        if len(choices) != r:
            raise ContractError("constraint/response alignment lost")
        for k in range(r):
            j = p + k
            allowed = torch.tensor(choices[k], device=logits.device, dtype=torch.long)
            token = int(batch["input_ids"][i, j])
            where = (allowed == token).nonzero().flatten()
            if where.numel() != 1:
                raise ContractError("generated token not in actor constraint")
            values = torch.log_softmax(logits[i, j - 1].float()[allowed], dim=0)
            lp[i, j] = values[where[0]]
            entropy[i, j] = -(values.exp() * values).sum()
    return lp, entropy
