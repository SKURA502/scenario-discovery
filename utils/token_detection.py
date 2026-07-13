from typing import List


_EOS_TOKENS: List[str] = [
    # Llama 3 / 3.1 / 3.2
    "<|eot_id|>",
    "<|end_of_text|>",
    # Llama 2 / Mistral / Mixtral / Gemma (sentence-piece)
    "</s>",
    # GPT-2 / GPT-NeoX / Phi / ChatGLM / Qwen (some versions)
    "<|endoftext|>",
    # Qwen 2 / Yi / InternLM2 (chat templates)
    "<|im_end|>",
    # DeepSeek
    "<|end_of_text|>",
    "<|EOT|>",
    # Gemma 2
    "<eos>",
    "<end_of_turn>",
]

_NOISE_TOKENS: List[str] = [
    "!",
    "¡",
    "!!",
    "!!!",
    "!!!!",
    "!!!!!",
    " !",
    " ?",
    "?",
    "…",
    "...",
]


def _detect_token_ids(tokenizer, token_strs: List[str]) -> List[int]:
    """Return the list of token-ids that correspond to any token in
    *token_strs* present in *tokenizer*'s vocabulary."""
    ids: List[int] = []
    for tok in token_strs:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid != tokenizer.unk_token_id:
            ids.append(int(tid))
    return sorted(set(ids))
