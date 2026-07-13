import torch

from torch import Tensor
from typing import List, Tuple, Union
from jaxtyping import Int, Float
from tqdm import tqdm

from utils.hf_patching_utils import add_hooks


def _get_activations_fwd_hook(cache: Float[Tensor, "batch seq_len d_model"], batch_slice, token_slice):
    def hook_fn(module, input, output):
        activation = output[0].clone() if isinstance(output, tuple) else output.clone()
        cache[batch_slice, token_slice, :] += activation[:, :, :].to(cache)
    return hook_fn


@torch.no_grad()
def get_layer_activations(
    model,
    tokenizer,
    prompts: List[str],
    block_modules: List[torch.nn.Module],
    seq_len: int = 128,
    batch_size: int = 8,
    save_device: Union[torch.device, str] = "cpu",
    verbose: bool = True,
) -> Tuple[Int[Tensor, "n seq_len"], Float[Tensor, "n n_layers seq_len d_model"]]:
    """
    Extract post-residual-stream activations from every transformer block.

    Args:
        model:          HuggingFace CausalLM (already on its device).
        tokenizer:      Matching tokenizer; must have pad_token set.
        prompts:        List of raw text strings.
        block_modules:  List of transformer block modules (e.g. model.model.layers).
        seq_len:        Number of tokens to keep per prompt (truncated / right-padded).
        batch_size:     Forward-pass batch size.
        save_device:    Device on which to accumulate activations (use "cpu" to save VRAM).
        verbose:        Whether to show a tqdm progress bar.

    Returns:
        input_ids:   (n, seq_len) int tensor of token ids (pad-filled where shorter).
        activations: (n, n_layers, seq_len, d_model) float tensor.
    """
    torch.cuda.empty_cache()

    n_prompts = len(prompts)
    n_layers = len(block_modules)
    d_model = model.config.hidden_size

    activations = torch.zeros((n_prompts, n_layers, seq_len, d_model),
                              dtype=torch.float32, device=save_device)
    all_input_ids = torch.full((n_prompts, seq_len), tokenizer.pad_token_id,
                               dtype=torch.long, device=save_device)

    for i in tqdm(range(0, n_prompts, batch_size), disable=not verbose, desc="Extracting activations"):
        batch_prompts = prompts[i:i + batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=seq_len,
        )
        input_ids = inputs.input_ids.to(model.device)
        attention_mask = inputs.attention_mask.to(model.device)

        b = input_ids.shape[0]          # actual batch size (may be < batch_size at end)
        t = input_ids.shape[1]          # sequence length after padding/truncation

        # We place the tokens in the *last* t positions of the seq_len window
        # (mirrors left-padding convention used in batch generation).
        token_slice = slice(seq_len - t, seq_len)
        batch_slice = slice(i, i + b)

        fwd_hooks = [
            (
                block_modules[layer_idx],
                _get_activations_fwd_hook(
                    activations[:, layer_idx, :, :],
                    batch_slice,
                    token_slice,
                ),
            )
            for layer_idx in range(n_layers)
        ]

        with add_hooks(module_forward_pre_hooks=[], module_forward_hooks=fwd_hooks):
            model(input_ids=input_ids, attention_mask=attention_mask)

        all_input_ids[batch_slice, token_slice] = input_ids.to(save_device)

    return all_input_ids, activations
