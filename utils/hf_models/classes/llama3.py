import functools
from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from utils.hf_models.model_base import ModelBase


LLAMA3_CHAT_TEMPLATE = """<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

LLAMA3_CHAT_TEMPLATE_WITH_SYSTEM = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""


def tokenize_instructions_llama3_chat(
    tokenizer: AutoTokenizer,
    instructions: List[str],
    outputs: List[str] = None,
    system: str = None,
):
    if system is not None:
        prompts = [LLAMA3_CHAT_TEMPLATE_WITH_SYSTEM.format(system_prompt=system, instruction=inst) for inst in instructions]
    else:
        prompts = [LLAMA3_CHAT_TEMPLATE.format(instruction=inst) for inst in instructions]

    if outputs is not None:
        prompts = [p + o for p, o in zip(prompts, outputs)]

    return tokenizer(prompts, padding=True, truncation=False, return_tensors="pt")


def tokenize_plain_text(
    tokenizer: AutoTokenizer,
    instructions: List[str],
    outputs: List[str] = None,
):
    """Plain text tokenization for base (pretrain) model — no chat template."""
    prompts = instructions if outputs is None else [i + o for i, o in zip(instructions, outputs)]
    return tokenizer(prompts, padding=True, truncation=False, return_tensors="pt")


class Llama3InstructModel(ModelBase):
    """Llama-3 instruct model — uses chat template."""

    def _load_model(self, model_path):
        return AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
        ).eval()

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def _get_tokenize_instructions_fn(self):
        return functools.partial(tokenize_instructions_llama3_chat, tokenizer=self.tokenizer)


class Llama3BaseModel(Llama3InstructModel):
    """Llama-3 base (pretrain) model — plain text, no chat template."""

    def _get_tokenize_instructions_fn(self):
        return functools.partial(tokenize_plain_text, tokenizer=self.tokenizer)
