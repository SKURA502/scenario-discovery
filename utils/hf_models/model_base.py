from abc import ABC, abstractmethod

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from utils.hf_patching_utils import add_hooks


class ModelBase(ABC):

    def __init__(self, model_path, model_name):
        self.model_path = model_path
        self.model_name = model_name
        self.model: AutoModelForCausalLM = self._load_model(model_path)
        self.tokenizer: AutoTokenizer = self._load_tokenizer(model_path)
        self.tokenize_instructions_fn = self._get_tokenize_instructions_fn()

    def del_model(self):
        if hasattr(self, 'model') and self.model is not None:
            del self.model

    @abstractmethod
    def _load_model(self, model_path):
        pass

    @abstractmethod
    def _load_tokenizer(self, model_path):
        pass

    @abstractmethod
    def _get_tokenize_instructions_fn(self):
        pass

    @torch.no_grad()
    def generate_completions(self, instructions, outputs=None, fwd_pre_hooks=[], fwd_hooks=[], batch_size=8, max_new_tokens=64, generation_config=None):
        if generation_config is None:
            generation_config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False)
            generation_config.pad_token_id = self.tokenizer.pad_token_id
            generation_config.padding_side = self.tokenizer.padding_side

        completions = []

        for i in tqdm(range(0, len(instructions), batch_size)):
            if outputs is not None:
                tokenized = self.tokenize_instructions_fn(instructions=instructions[i:i+batch_size], outputs=outputs[i:i+batch_size])
            else:
                tokenized = self.tokenize_instructions_fn(instructions=instructions[i:i+batch_size])

            with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=fwd_hooks):
                generation_toks = self.model.generate(
                    input_ids=tokenized.input_ids.to(self.model.device),
                    attention_mask=tokenized.attention_mask.to(self.model.device),
                    generation_config=generation_config,
                )

            generation_toks = generation_toks[:, tokenized.input_ids.shape[-1]:]
            for generation in generation_toks:
                completions.append(self.tokenizer.decode(generation, skip_special_tokens=True).strip())

        return completions
