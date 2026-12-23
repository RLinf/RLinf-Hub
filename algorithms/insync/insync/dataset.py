# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RLinf's VLM base dataset with ``data.apply_chat_template_kwargs`` passed to the chat template.

InSync's SFT planner was fine-tuned with Qwen3.5 thinking off, so its prompts must be
rendered with ``enable_thinking=False``.
"""

from collections.abc import Mapping
from typing import Any

from rlinf.data.datasets.vlm.base import VLMBaseDataset

# VLMBaseDataset.process_inputs sets these to render the prompt as text.
_RESERVED_KWARGS = frozenset({"tokenize", "add_generation_prompt"})


class _ChatTemplateKwargs:
    def __init__(self, processor, kwargs: dict[str, Any]):
        self._processor = processor
        self._kwargs = kwargs

    def apply_chat_template(self, messages, **kwargs):
        return self._processor.apply_chat_template(
            messages, **{**self._kwargs, **kwargs}
        )

    def __call__(self, *args, **kwargs):
        return self._processor(*args, **kwargs)


class InsyncPlannerDataset(VLMBaseDataset):
    def __init__(self, data_paths, config, tokenizer, eval_dataset: bool = False):
        kwargs = config.data.get("apply_chat_template_kwargs") or {}
        if not isinstance(kwargs, Mapping):
            raise TypeError(
                "Expected data.apply_chat_template_kwargs to be a mapping, "
                f"got {type(kwargs).__name__}"
            )
        if reserved := sorted(_RESERVED_KWARGS & set(kwargs)):
            raise ValueError(
                f"data.apply_chat_template_kwargs cannot set {reserved}: "
                "the dataset sets them to render the prompt as text"
            )
        if kwargs and not config.data.use_chat_template:
            raise ValueError(
                "data.apply_chat_template_kwargs is set but data.use_chat_template "
                "is False, so the kwargs would never reach the chat template"
            )
        self.apply_chat_template_kwargs = dict(kwargs)
        super().__init__(data_paths, config, tokenizer, eval_dataset=eval_dataset)

    def process_inputs(self, processor, **kwargs):
        return VLMBaseDataset.process_inputs(
            _ChatTemplateKwargs(processor, self.apply_chat_template_kwargs), **kwargs
        )
