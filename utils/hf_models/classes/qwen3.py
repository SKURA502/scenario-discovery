import functools
from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from utils.hf_models.model_base import ModelBase


# Qwen3 uses ChatML format.
# /no_think in the system prompt disables the thinking (reasoning) mode,
# which is essential when max_new_tokens is small (e.g. judge use-case with 8 tokens).
QWEN3_CHAT_TEMPLATE = """\
<|im_start|>system
/no_think<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
"""

QWEN3_CHAT_TEMPLATE_WITH_SYSTEM = """\
<|im_start|>system
{system_prompt}<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
"""


def tokenize_instructions_qwen3_chat(
    tokenizer: AutoTokenizer,
    instructions: List[str],
    outputs: List[str] = None,
    system: str = None,
):
    if system is not None:
        prompts = [QWEN3_CHAT_TEMPLATE_WITH_SYSTEM.format(system_prompt=system, instruction=inst) for inst in instructions]
    else:
        prompts = [QWEN3_CHAT_TEMPLATE.format(instruction=inst) for inst in instructions]

    if outputs is not None:
        prompts = [p + o for p, o in zip(prompts, outputs)]

    return tokenizer(prompts, padding=True, truncation=False, return_tensors="pt")


class Qwen3InstructModel(ModelBase):
    """Qwen3 instruct model — uses ChatML template with thinking mode disabled."""

    def _load_model(self, model_path):
        return AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
        ).eval()

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def _get_tokenize_instructions_fn(self):
        return functools.partial(tokenize_instructions_qwen3_chat, tokenizer=self.tokenizer)
