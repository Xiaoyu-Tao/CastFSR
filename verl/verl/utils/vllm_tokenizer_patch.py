# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local vLLM tokenizer patches used by AgentRFT integrations."""

from __future__ import annotations


def apply_vllm_tokenizer_patches() -> None:
    """Apply tokenizer patch needed by local rollout integrations.

    Patch the shared HF tokenizer entrypoint instead of vLLM internals so the
    fix survives different vLLM package layouts in local environments.
    """
    from transformers import AutoTokenizer

    try:
        from transformers.models.qwen2 import tokenization_qwen2
    except Exception:
        tokenization_qwen2 = None

    if tokenization_qwen2 is not None:
        qwen2_tokenizer_cls = getattr(tokenization_qwen2, "Qwen2Tokenizer", None)
        if qwen2_tokenizer_cls is not None and not getattr(
            qwen2_tokenizer_cls, "_verl_fix_mistral_regex_init_patched", False
        ):
            original_qwen2_init = qwen2_tokenizer_cls.__init__

            def patched_qwen2_init(self, *args, **kwargs):
                kwargs.pop("fix_mistral_regex", None)
                return original_qwen2_init(self, *args, **kwargs)

            qwen2_tokenizer_cls.__init__ = patched_qwen2_init
            qwen2_tokenizer_cls._verl_fix_mistral_regex_init_patched = True

    if getattr(AutoTokenizer, "_verl_fix_mistral_regex_patched", False):
        return

    original_from_pretrained = AutoTokenizer.from_pretrained

    @classmethod
    def patched_from_pretrained(cls, path_or_repo_id, *args, **kwargs):
        kwargs.setdefault("fix_mistral_regex", True)
        return original_from_pretrained(path_or_repo_id, *args, **kwargs)

    AutoTokenizer.from_pretrained = patched_from_pretrained
    AutoTokenizer._verl_fix_mistral_regex_patched = True
