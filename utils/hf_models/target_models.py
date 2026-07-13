"""target_models.py

interpretability pipeline 共用的「目标模型」单一事实来源：与模型相关、与具体脚本无关。

- TARGET_MODELS: 短名 -> {model_path, sae_base_dir, response_model_key} 的 registry
- resolve_target_model: 按短名取配置
- load_tokenizer / load_text_model: 处理 mistral3(ministral) 的 FP8 反量化与 regex 修复
- get_num_hidden_layers / get_transformer_layers / run_backbone_only: 跨模型架构导航

新增一个目标模型只改这里，下游脚本（cross_layer_gradient / screen_steering_cav /
build_feature_activation_quantiles / cav_gradient_stability ...）自动生效。
"""

import os

# Must be set before `import transformers` so hub_kernels._kernels_enabled = False.
# ministral3 uses @use_kernel_forward_from_hub and @use_kernel_func_from_hub decorators
# which in TRAINING mode (gradient computation) switch to hub kernels that add ~10x overhead.
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    FineGrainedFP8Config,
)

# ── 模型 / SAE 源根目录 ─────────────────────────────────────────────────────────
MODEL_ROOT = "/path/to/models"
SAE_ROOT = "/path/to/sae"
DEFAULT_TARGET_MODEL = "llama-3.1-8b-instruct"

TARGET_MODELS = {
    "qwen3.5-9b": {
        "model_path": f"{MODEL_ROOT}/Qwen/Qwen3.5-9B",
        "sae_base_dir": f"{SAE_ROOT}/Qwen3.5-9B-Mixed/safety-dictionary-topk",
        "response_model_key": "Qwen3.5-9B",
    },
    "llama-3.1-8b-instruct": {
        "model_path": f"{MODEL_ROOT}/LLM-Research/Meta-Llama-3___1-8B-Instruct",
        "sae_base_dir": f"{SAE_ROOT}/Llama-3.1-8B-Mixed/safety-dictionary-topk",
        "response_model_key": "Meta-Llama-3.1-8B-Instruct",
    },
    "ministral-3-8b-instruct-2512": {
        "model_path": f"{MODEL_ROOT}/mistralai/Ministral-3-8B-Instruct-2512",
        "sae_base_dir": f"{SAE_ROOT}/Ministral-3-8B-Mixed/safety-dictionary-topk",
        "response_model_key": "Ministral-3-8B-Instruct-2512",
    },
}


def resolve_target_model(target_model: str) -> dict:
    try:
        return TARGET_MODELS[target_model]
    except KeyError as exc:
        raise ValueError(
            f"Unknown target_model={target_model!r}. "
            f"Choices: {', '.join(TARGET_MODELS.keys())}"
        ) from exc


def load_tokenizer(tokenizer_path: str):
    kwargs = {}
    path_l = tokenizer_path.lower()
    if "ministral" in path_l or "mistral" in path_l:
        kwargs["fix_mistral_regex"] = True
    kwargs["trust_remote_code"] = True
    return AutoTokenizer.from_pretrained(tokenizer_path, **kwargs)


def load_text_model(model_path: str, device: str):
    config = AutoConfig.from_pretrained(model_path)
    if config.model_type == "mistral3":
        return AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
            attn_implementation="sdpa",
            quantization_config=FineGrainedFP8Config(dequantize=True),
        )

    return AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )


def get_num_hidden_layers(model) -> int:
    num_hidden_layers = getattr(model.config, "num_hidden_layers", None)
    if num_hidden_layers is not None:
        return int(num_hidden_layers)
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None and getattr(text_config, "num_hidden_layers", None) is not None:
        return int(text_config.num_hidden_layers)
    raise AttributeError("Could not determine number of hidden layers from model config.")


def get_transformer_layers(model):
    """Return the list of transformer decoder layers for any supported model."""
    inner = model.model
    # Mistral3ForConditionalGeneration: model.model is Mistral3Model,
    # whose actual LLM lives in .language_model
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
        return inner.language_model.layers
    if hasattr(inner, "layers"):
        return inner.layers
    raise AttributeError(
        f"Cannot locate transformer layers on {type(inner).__name__}. "
        "Expected .layers or .language_model.layers"
    )


def run_backbone_only(model, input_ids, attention_mask):
    """Run the transformer backbone without the lm_head and without KV cache.

    Calling the full model (e.g. LlamaForCausalLM or Mistral3ForConditionalGeneration)
    computes logits over the full vocabulary for every sequence position, allocating a
    [B, L, vocab_size] tensor (~4 GB for L=1024, V=128K) that is never used here.
    Calling the backbone directly avoids that allocation entirely and also skips the
    DynamicCache creation that would otherwise consume ~2 GB per batch.
    """
    inner = model.model
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
        # Mistral3: convert input_ids → inputs_embeds in the multimodal wrapper,
        # then call the text LM backbone directly.
        inputs_embeds = inner.get_input_embeddings()(input_ids)
        inner.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        )
    else:
        # Standard CausalLM (Llama, Qwen, …): model.model is the backbone.
        inner(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
