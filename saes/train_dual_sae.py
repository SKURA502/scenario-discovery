#!/usr/bin/env python3
"""train_dual_sae.py

Trains a TopK SAE on mixed activations from:
  - Two models from the same family (e.g. Llama / Qwen / Ministral base+instruct)
    in --mode dual
  - Or a single model in --mode base | instruct
  - Two datasets: SlimPajama (50%) + BeaverTails (50%)

BeaverTails data is loaded from a pre-generated JSONL file where each line contains
the original record fields plus:
  "model_responses": {
      "Meta-Llama-3.1-8B-Instruct": "..."
  }
Use generate_beaver_responses.py to produce this file first.

Modes:
  dual    - Standard mixed SAE: 50% base + 50% instruct activations shuffled together.
  base    - Single base model (100% base activations).
  instruct- Single instruct model (100% instruct activations).

Loss is logged to a local CSV file every --log_steps steps.

Usage:
  python train_dual_sae.py \\
    --mode dual \\
    --target_model qwen3.5-9b \\
    --layer 16 \\
    --device cuda:0

Key output files (inside the auto-generated save dir):
  ae.pt          - final SAE weights (state_dict)
  config.json    - trainer + run configuration
  loss_log.csv   - loss metrics every 100 steps
  token_freq.pt  - token frequency stats from activation buffer(s)
"""

import os

# ── Path constants ────────────────────────────────────────────────────────────
SLIMPAJAMA_DISK_PATH = os.getenv("SLIMPAJAMA_DISK_PATH", "")
BEAVERTAILS_JSONL = (
    os.getenv("BEAVERTAILS_RESPONSES_JSONL", "")
)
MODEL_ROOT = os.getenv("MODEL_ROOT", "")
SAE_ROOT = os.getenv("SAE_ROOT", "")
MODEL_RESPONSES_KEY = "model_responses"
DEFAULT_TARGET_MODEL = "llama-3.1-8b-instruct"
DEFAULT_DEVICE = "cuda:0"
DEFAULT_TARGET_L0 = 64
DEFAULT_DICT_SIZE = 65536
DEFAULT_NUM_TOKENS = 500_000_000
DEFAULT_CONTEXT_LENGTH = 4096
DEFAULT_LLM_BATCH_SIZE = 64
DEFAULT_SAE_BATCH_SIZE = 2048
LOG_STEPS = 100

TARGET_MODELS = {
    "qwen3.5-9b": {
        "base_model_path": f"{MODEL_ROOT}/Qwen/Qwen3.5-9B-Base",
        "instruct_model_path": f"{MODEL_ROOT}/Qwen/Qwen3.5-9B",
        "response_model_key": "Qwen3.5-9B",
        "llm_config_key": "Qwen/Qwen3-8B",
        "save_roots": {
            "dual": f"{SAE_ROOT}/Qwen3.5-9B-Mixed/safety-dictionary-topk",
            "base": f"{SAE_ROOT}/Qwen3.5-9B-Base/safety-dictionary-topk",
            "instruct": f"{SAE_ROOT}/Qwen3.5-9B-Instruct/safety-dictionary-topk",
        },
    },
    "llama-3.1-8b-instruct": {
        "base_model_path": f"{MODEL_ROOT}/LLM-Research/Meta-Llama-3___1-8B",
        "instruct_model_path": f"{MODEL_ROOT}/LLM-Research/Meta-Llama-3___1-8B-Instruct",
        "response_model_key": "Meta-Llama-3.1-8B-Instruct",
        "llm_config_key": "Llama/Llama-3.1-8B",
        "save_roots": {
            "dual": f"{SAE_ROOT}/Llama-3.1-8B-Mixed/safety-dictionary-topk",
            "base": f"{SAE_ROOT}/Llama-3.1-8B-Base/safety-dictionary-topk",
            "instruct": f"{SAE_ROOT}/Llama-3.1-8B-Instruct/safety-dictionary-topk",
        },
    },
    "ministral": {
        "base_model_path": f"{MODEL_ROOT}/mistralai/Ministral-3-8B-Base-2512",
        "instruct_model_path": f"{MODEL_ROOT}/mistralai/Ministral-3-8B-Instruct-2512",
        "response_model_key": "Ministral-3-8B-Instruct-2512",
        "llm_config_key": "Ministral/Ministral-3-8B",
        "save_roots": {
            "dual": f"{SAE_ROOT}/Ministral-3-8B-Mixed/safety-dictionary-topk",
            "base": f"{SAE_ROOT}/Ministral-3-8B-Base/safety-dictionary-topk",
            "instruct": f"{SAE_ROOT}/Ministral-3-8B-Instruct/safety-dictionary-topk",
        },
    },
}

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]  = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"]   = "expandable_segments:True"

import sys
DICTIONARY_LEARNING_ROOT = os.getenv("DICTIONARY_LEARNING_ROOT")
if DICTIONARY_LEARNING_ROOT:
    sys.path.insert(0, DICTIONARY_LEARNING_ROOT)

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
import torch as t
import torch.nn.functional as F
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    FineGrainedFP8Config,
)

import demo_config
from dictionary_learning.dictionary_learning.pytorch_buffer import ActivationBuffer
from dictionary_learning.dictionary_learning.trainers.top_k import (
    TopKTrainer,
    AutoEncoderTopK,
    geometric_median,
)
from dictionary_learning.dictionary_learning.trainers.trainer import (
    set_decoder_norm_to_unit_norm,
    remove_gradient_parallel_to_decoder_directions,
)
import dictionary_learning.dictionary_learning.utils as utils
import kernels.utils as kernel_utils


def enable_trusted_kernel_loading():
    def _skip_trust_check(repo_id, trust_remote_code):
        return None

    kernel_utils._check_trust_remote_code = _skip_trust_check


enable_trusted_kernel_loading()


# ── Data loading ───────────────────────────────────────────────────────────────

def _load_slimpajama_dataset():
    print(f"Loading SlimPajama from {SLIMPAJAMA_DISK_PATH}/train …")
    arrow_files = sorted(Path(SLIMPAJAMA_DISK_PATH, "train").glob("*.arrow"))
    if not arrow_files:
        raise FileNotFoundError(
            f"No SlimPajama arrow shards found under {SLIMPAJAMA_DISK_PATH}/train"
        )
    print(f"SlimPajama: local arrow shards ready ({len(arrow_files)} files)")
    return arrow_files


def _load_beavertails(
    jsonl_path: str,
    response_model_key: str,
) -> list:
    """
    Load (prompt, response) pairs from the pre-generated JSONL file.
    Each line must contain 'prompt' and model_responses[response_model_key].
    """
    print(f"Loading BeaverTails from {jsonl_path} …")
    examples = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            model_responses = d.get(MODEL_RESPONSES_KEY, {})
            response = None
            if isinstance(model_responses, dict):
                response = model_responses.get(response_model_key)
            if not response:
                continue
            examples.append((d["prompt"], response))
    print(f"BeaverTails: {len(examples):,} examples")
    return examples


# ── Text generators ────────────────────────────────────────────────────────────

def slimpajama_generator(slimpajama_files, tokenizer):
    bos = tokenizer.bos_token or ""

    def gen():
        while True:
            for arrow_file in slimpajama_files:
                with pa.memory_map(str(arrow_file), "r") as source:
                    reader = ipc.open_stream(source)
                    for batch in reader:
                        texts = batch.column("text")
                        for i in range(len(texts)):
                            text = texts[i].as_py()
                            # Keep each dataset row isolated so attention never crosses samples.
                            yield bos + text

    return gen()


def beavertails_generator(beaver_examples, chat_tokenizer):
    eos = chat_tokenizer.eos_token or ""
    printed_first_template = False

    def _fmt(prompt, response):
        nonlocal printed_first_template
        try:
            conv = [
                {"role": "user",      "content": prompt},
                {"role": "assistant", "content": response},
            ]
            rendered = chat_tokenizer.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=False
            )
            if not printed_first_template:
                print("\n" + "=" * 60)
                print("First BeaverTails sample rendered with chat template")
                print("=" * 60)
                print(rendered)
                print("=" * 60 + "\n")
                printed_first_template = True
            return rendered
        except Exception:
            bos = chat_tokenizer.bos_token or ""
            rendered = f"{bos}User: {prompt}\n\nAssistant: {response}{eos}"
            if not printed_first_template:
                print("\n" + "=" * 60)
                print("First BeaverTails sample fell back to plain formatting")
                print("=" * 60)
                print(rendered)
                print("=" * 60 + "\n")
                printed_first_template = True
            return rendered

    n = len(beaver_examples)

    def gen():
        idx = 0
        while True:
            prompt, response = beaver_examples[idx % n]
            idx += 1
            yield _fmt(prompt, response)

    return gen()


def mixed_generator(gen_a, gen_b):
    while True:
        yield next(gen_a)
        yield next(gen_b)


def resolve_target_model(target_model: str) -> dict:
    try:
        return TARGET_MODELS[target_model]
    except KeyError as exc:
        raise ValueError(
            f"Unknown target_model={target_model!r}. "
            f"Choices: {', '.join(TARGET_MODELS.keys())}"
        ) from exc


def resolve_runtime_config(args):
    target_cfg = resolve_target_model(args.target_model)
    return (
        target_cfg["llm_config_key"],
        DEFAULT_CONTEXT_LENGTH,
        DEFAULT_LLM_BATCH_SIZE,
        DEFAULT_SAE_BATCH_SIZE,
        t.bfloat16,
    )


def resolve_save_dir(target_model: str, mode: str, layer: int) -> Path:
    target_cfg = resolve_target_model(target_model)
    return Path(target_cfg["save_roots"][mode]) / f"layer-{layer}"


def model_label(model_path: str) -> str:
    return Path(model_path).name


def load_tokenizer(tokenizer_path: str):
    kwargs = {}
    path_l = tokenizer_path.lower()
    if "ministral" in path_l or "mistral" in path_l:
        kwargs["fix_mistral_regex"] = True
    kwargs["trust_remote_code"] = True
    return AutoTokenizer.from_pretrained(tokenizer_path, **kwargs)


def load_text_model(model_path: str, dtype, device: str):
    config = AutoConfig.from_pretrained(model_path)
    if config.model_type == "mistral3":
        return AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=dtype,
            device_map=device,
            trust_remote_code=True,
            attn_implementation="sdpa",
            quantization_config=FineGrainedFP8Config(dequantize=True),
        )

    return AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        device_map=device,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )


def get_pad_token_id(model) -> int | None:
    pad_token_id = getattr(model.config, "pad_token_id", None)
    if pad_token_id is not None:
        return pad_token_id
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None:
        return getattr(text_config, "pad_token_id", None)
    return None


def ensure_pad_token_id(model, fallback_pad_token_id: int | None):
    pad_token_id = get_pad_token_id(model)
    if pad_token_id is None:
        pad_token_id = fallback_pad_token_id
    if pad_token_id is None:
        return
    setattr(model.config, "pad_token_id", pad_token_id)
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None:
        setattr(text_config, "pad_token_id", pad_token_id)


# ── Dual activation buffer (shuffled, for dual mode) ──────────────────────────

class DualActivationBuffer:
    """
    Fetches half a batch from the base buffer and half from the instruct
    buffer, moves both to sae_device, concatenates, and shuffles.
    """

    def __init__(self, base_buffer, instruct_buffer, out_batch_size, sae_device):
        self.base_buffer     = base_buffer
        self.instruct_buffer = instruct_buffer
        self.out_batch_size  = out_batch_size
        self.sae_device      = sae_device

    def __iter__(self):
        return self

    def __next__(self):
        half      = self.out_batch_size // 2
        base_acts = next(self.base_buffer)[:half].to(self.sae_device)
        inst_acts = next(self.instruct_buffer)[:half].to(self.sae_device)
        combined  = t.cat([base_acts, inst_acts], dim=0)
        perm      = t.randperm(len(combined), device=self.sae_device)
        return combined[perm]

    @property
    def token_freq(self):
        bf  = self.base_buffer.token_freq.to(self.sae_device)
        inf = self.instruct_buffer.token_freq.to(self.sae_device)
        max_size = max(bf.shape[0], inf.shape[0])
        if bf.shape[0]  < max_size: bf  = t.nn.functional.pad(bf,  (0, max_size - bf.shape[0]))
        if inf.shape[0] < max_size: inf = t.nn.functional.pad(inf, (0, max_size - inf.shape[0]))
        return bf + inf


def instrument_activation_buffer(buffer, label: str):
    del label
    return buffer



# ── Norm factor (for activation normalisation) ────────────────────────────────

def compute_norm_factor(data, steps: int = 100) -> float:
    """Estimate the mean squared norm over `steps` batches."""
    total, count = 0.0, 0
    print("Computing activation norm factor …")
    for i, act in enumerate(tqdm(data, total=steps)):
        if i >= steps:
            break
        if isinstance(act, tuple):
            act = t.cat(act, dim=0)
        total += t.mean(t.sum(act.float() ** 2, dim=1)).item()
        count += 1
    avg = total / count
    norm_factor = math.sqrt(avg)
    print(f"  avg mean-sq-norm = {avg:.4f}  →  norm_factor = {norm_factor:.4f}")
    return norm_factor


# ── Loss logging helpers (dual / single mode) ──────────────────────────────────

CSV_FIELDS = [
    "step", "elapsed_s",
    "l2_loss", "auxk_loss", "loss",
    "l0", "frac_variance_explained",
    "effective_l0", "dead_features",
]


def open_csv(path: str):
    f = open(path, "w", newline="")
    writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    writer.writeheader()
    f.flush()
    return f, writer


def log_step(
    writer,
    csv_file,
    trainer: TopKTrainer,
    act: t.Tensor,
    step: int,
    t0: float,
    norm_factor: float,
):
    """Compute metrics for one batch and write one CSV row."""
    with t.no_grad():
        act_n = act / norm_factor

        f, top_acts, top_indices, post_relu = trainer.ae.encode(
            act_n, return_topk=True, use_threshold=False
        )
        x_hat = trainer.ae.decode(f)

        e            = act_n - x_hat
        l2_loss      = e.pow(2).sum(dim=-1).mean().item()
        auxk_loss    = trainer.pre_norm_auxk_loss
        if isinstance(auxk_loss, t.Tensor):
            auxk_loss = auxk_loss.item()
        total_loss   = l2_loss + trainer.auxk_alpha * (auxk_loss if auxk_loss > 0 else 0)

        l0 = (f != 0).float().sum(dim=-1).mean().item()

        total_var    = t.var(act_n, dim=0).sum()
        resid_var    = t.var(e, dim=0).sum()
        fve          = (1 - resid_var / total_var).item()

    row = {
        "step":                  step,
        "elapsed_s":             round(time.time() - t0, 1),
        "l2_loss":               round(l2_loss, 6),
        "auxk_loss":             round(auxk_loss if isinstance(auxk_loss, float) else -1, 6),
        "loss":                  round(total_loss, 6),
        "l0":                    round(l0, 3),
        "frac_variance_explained": round(fve, 6),
        "effective_l0":          trainer.effective_l0,
        "dead_features":         trainer.dead_features,
    }
    writer.writerow(row)
    csv_file.flush()
    return row



# ── Argument parsing ───────────────────────────────────────────────────────────

def get_args():
    parser = argparse.ArgumentParser(
        description="Train TopK SAE on single- or dual-model activations"
    )
    parser.add_argument("--mode", type=str, default="dual",
                        choices=["dual", "base", "instruct"],
                        help="Training mode (default: dual)")
    parser.add_argument("--target_model", type=str, default=DEFAULT_TARGET_MODEL,
                        choices=list(TARGET_MODELS.keys()),
                        help="Fixed target model family to train against.")
    parser.add_argument("--layer", type=int, required=True,
                        help="Transformer layer to extract residual-stream activations from")
    parser.add_argument("--target_l0", type=int, default=DEFAULT_TARGET_L0,
                        help="Target number of active SAE features per token (default: 64)")
    parser.add_argument("--dict_size", type=int, default=DEFAULT_DICT_SIZE,
                        help=f"SAE dictionary width (default: {DEFAULT_DICT_SIZE})")
    parser.add_argument("--num_tokens", type=int, default=DEFAULT_NUM_TOKENS,
                        help=f"Total training tokens (default: {DEFAULT_NUM_TOKENS})")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE,
                        help=f"Single GPU device for model + SAE (default: {DEFAULT_DEVICE})")
    return parser.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = get_args()
    random.seed(42)
    t.manual_seed(42)

    target_cfg = resolve_target_model(args.target_model)
    base_model_path = target_cfg["base_model_path"]
    instruct_model_path = target_cfg["instruct_model_path"]
    response_model_key = target_cfg["response_model_key"]

    config_key, context_length, llm_batch_size, sae_batch_size, dtype = resolve_runtime_config(args)

    num_tokens   = args.num_tokens
    steps        = int(num_tokens / sae_batch_size)
    dict_size    = args.dict_size

    buffer_tokens   = 250_000
    num_buffer_ctxs = buffer_tokens // context_length
    buffer_refresh_batch_size = 1

    model_device = args.device
    save_path = resolve_save_dir(args.target_model, args.mode, args.layer)
    save_path.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    if args.mode == "dual":
        print(f"  TopK SAE Training  [mode: dual (shuffled)]")
        print("=" * 60)
        print(f"  Target model  : {args.target_model}")
        print(f"  Base model    : {base_model_path}  →  {args.device}")
        print(f"  Instruct      : {instruct_model_path}  →  {args.device}")
        print(f"  Packing       : one sample per context (padding filtered from buffer)")
        print(f"  SAE batch     : {sae_batch_size}  (half from each model)")
    else:
        model_path = base_model_path if args.mode == "base" else instruct_model_path
        print(f"  TopK SAE Training  [mode: {args.mode}]")
        print("=" * 60)
        print(f"  Target model  : {args.target_model}")
        print(f"  Model         : {model_path}  →  {model_device}")
        print(f"  Packing       : one sample per context (padding filtered from buffer)")
        print(f"  SAE batch     : {sae_batch_size}  (100% from {args.mode} model)")
    print(f"  Device        : {args.device}")
    print(f"  LLM config    : {config_key}")
    print(f"  Layer         : {args.layer}")
    print(f"  Target L0     : {args.target_l0}")
    print(f"  Dict size     : {dict_size:,}")
    print(f"  Total tokens  : {num_tokens:,}")
    print(f"  Steps         : {steps:,}")
    print(f"  Buffer/model  : {num_buffer_ctxs} ctxs  ({buffer_tokens:,} tokens)")
    print(
        f"  Refresh/model : {buffer_refresh_batch_size} ctxs  "
        f"({buffer_refresh_batch_size * context_length:,} tokens/refresh step)"
    )
    print(f"  BeaverTails   : {BEAVERTAILS_JSONL}")
    print(f"  Save dir      : {save_path}")
    print("=" * 60)

    slimpajama_ds   = _load_slimpajama_dataset()
    beaver_examples = _load_beavertails(
        BEAVERTAILS_JSONL,
        response_model_key=response_model_key,
    )

    if args.mode == "base":
        tokenizer_path = base_model_path
    else:
        tokenizer_path = instruct_model_path

    print(f"\nLoading tokenizer from {tokenizer_path} …")
    instruct_tok = load_tokenizer(tokenizer_path)

    def _make_data_gen():
        return mixed_generator(
            slimpajama_generator(slimpajama_ds, instruct_tok),
            beavertails_generator(beaver_examples, instruct_tok),
        )

    if args.mode == "dual":
        print(f"Loading base model on {args.device} …")
        base_model = load_text_model(base_model_path, dtype, args.device)
        if getattr(base_model.config, "hidden_size", None) is None:
            base_model.config.hidden_size = utils.get_hidden_size(base_model)
        ensure_pad_token_id(base_model, instruct_tok.eos_token_id)
        base_model = utils.truncate_model(base_model, args.layer)
        base_model.eval()

        print(f"Loading instruct model on {args.device} …")
        instruct_model = load_text_model(instruct_model_path, dtype, args.device)
        if getattr(instruct_model.config, "hidden_size", None) is None:
            instruct_model.config.hidden_size = utils.get_hidden_size(instruct_model)
        ensure_pad_token_id(instruct_model, instruct_tok.eos_token_id)
        instruct_model = utils.truncate_model(instruct_model, args.layer)
        instruct_model.eval()

        activation_dim = utils.get_hidden_size(base_model)
        half_batch     = sae_batch_size // 2

        base_buffer = ActivationBuffer(
            data=_make_data_gen(), model=base_model,
            submodule=utils.get_submodule(base_model, args.layer),
            n_ctxs=num_buffer_ctxs, ctx_len=context_length,
            refresh_batch_size=buffer_refresh_batch_size, out_batch_size=half_batch,
            io="out", d_submodule=activation_dim, device=args.device,
            add_special_tokens=False, remove_bos=demo_config.remove_bos,
            max_activation_norm_multiple=demo_config.max_activation_norm_multiple,
        )
        base_buffer = instrument_activation_buffer(base_buffer, "base")

        instruct_buffer = ActivationBuffer(
            data=_make_data_gen(), model=instruct_model,
            submodule=utils.get_submodule(instruct_model, args.layer),
            n_ctxs=num_buffer_ctxs, ctx_len=context_length,
            refresh_batch_size=buffer_refresh_batch_size, out_batch_size=half_batch,
            io="out", d_submodule=activation_dim, device=args.device,
            add_special_tokens=False, remove_bos=demo_config.remove_bos,
            max_activation_norm_multiple=demo_config.max_activation_norm_multiple,
        )
        instruct_buffer = instrument_activation_buffer(instruct_buffer, "instruct")

        act_buffer = DualActivationBuffer(
            base_buffer, instruct_buffer, sae_batch_size, args.device
        )

        lm_name = f"{model_label(base_model_path)}+{model_label(instruct_model_path)}"

    else:
        model_path = base_model_path if args.mode == "base" else instruct_model_path
        print(f"Loading {args.mode} model on {model_device} …")
        single_model = load_text_model(model_path, dtype, model_device)
        if getattr(single_model.config, "hidden_size", None) is None:
            single_model.config.hidden_size = utils.get_hidden_size(single_model)
        ensure_pad_token_id(single_model, instruct_tok.eos_token_id)
        single_model = utils.truncate_model(single_model, args.layer)
        single_model.eval()

        activation_dim = utils.get_hidden_size(single_model)

        single_buffer = ActivationBuffer(
            data=_make_data_gen(), model=single_model,
            submodule=utils.get_submodule(single_model, args.layer),
            n_ctxs=num_buffer_ctxs, ctx_len=context_length,
            refresh_batch_size=buffer_refresh_batch_size, out_batch_size=sae_batch_size,
            io="out", d_submodule=activation_dim, device=model_device,
            add_special_tokens=False, remove_bos=demo_config.remove_bos,
            max_activation_norm_multiple=demo_config.max_activation_norm_multiple,
        )
        single_buffer = instrument_activation_buffer(single_buffer, args.mode)

        class _SingleBufferAdapter:
            def __init__(self, buf, sae_dev):
                self._buf = buf; self._sae_dev = sae_dev
            def __iter__(self): return self
            def __next__(self): return next(self._buf).to(self._sae_dev)
            @property
            def token_freq(self): return self._buf.token_freq.to(self._sae_dev)

        act_buffer = _SingleBufferAdapter(single_buffer, args.device)
        lm_name = f"{model_label(model_path)}_{args.mode}"

    submodule_name = f"resid_post_layer_{args.layer}"
    print(f"Activation dim : {activation_dim}")
    print(f"Submodule      : {submodule_name}\n")

    norm_factor = compute_norm_factor(act_buffer, steps=100)

    # ── LR schedule params (shared by all modes) ──────────────────────────────
    warmup_steps = min(demo_config.WARMUP_STEPS, steps // 4)
    decay_start  = min(max(int(steps * demo_config.DECAY_START_FRACTION), warmup_steps + 1), steps - 1)
    anneal_end   = int(steps * demo_config.K_ANNEAL_END_FRACTION)

    # ── Build trainer ─────────────────────────────────────────────────────────
    trainer = TopKTrainer(
        steps          = steps,
        activation_dim = activation_dim,
        dict_size      = dict_size,
        k              = args.target_l0,
        layer          = args.layer,
        lm_name        = lm_name,
        lr             = demo_config.learning_rates[0],
        warmup_steps   = warmup_steps,
        decay_start    = decay_start,
        k_anneal_steps = anneal_end,
        seed           = 42,
        device         = args.device,
        submodule_name = submodule_name,
    )

    # ── Save config ───────────────────────────────────────────────────────────
    run_config = {
        "mode":           args.mode,
        "target_model":   args.target_model,
        "llm_config_key": config_key,
        "norm_factor":    norm_factor,
        "num_tokens":     num_tokens,
        "context_length": context_length,
        "llm_batch_size": llm_batch_size,
        "sae_batch_size": sae_batch_size,
        "dtype":          str(dtype).split(".")[-1],
        "layer":          args.layer,
        "target_l0":      args.target_l0,
        "dict_size":      dict_size,
        "beaver_jsonl":   BEAVERTAILS_JSONL,
        "beaver_response_model_key": response_model_key,
        "tokenizer_path": tokenizer_path,
        "device":         args.device,
    }
    if args.mode == "dual":
        run_config["base_model"]     = base_model_path
        run_config["instruct_model"] = instruct_model_path
    elif args.mode == "base":
        run_config["base_model"] = base_model_path
    else:
        run_config["instruct_model"] = instruct_model_path

    with open(save_path / "config.json", "w") as f:
        json.dump(run_config, f, indent=2)

    # ── Open CSV log ──────────────────────────────────────────────────────────
    csv_path = save_path / "loss_log.csv"
    csv_file, csv_writer = open_csv(str(csv_path))
    print(f"Loss log → {csv_path}\n")

    # ── Training loop ─────────────────────────────────────────────────────────
    autocast_ctx = t.autocast(device_type="cuda", dtype=t.bfloat16)
    t0 = time.time()
    print("Starting training …\n")

    for step, act in enumerate(tqdm(act_buffer, total=steps, desc="Training")):
        if step >= steps:
            break

        # ── Logging ───────────────────────────────────────────────────────────
        if step % LOG_STEPS == 0:
            act_n = act.to(dtype=t.bfloat16)
            row = log_step(csv_writer, csv_file, trainer, act_n, step, t0, norm_factor)
            tqdm.write(
                f"step {step:>7,}  "
                f"l2={row['l2_loss']:.4f}  l0={row['l0']:.1f}  "
                f"fve={row['frac_variance_explained']:.4f}  dead={row['dead_features']}"
            )

        # ── Training step ─────────────────────────────────────────────────────
        with autocast_ctx:
            act_norm = act.to(dtype=t.bfloat16) / norm_factor
            trainer.update(step, act_norm)

    # ── Final save ─────────────────────────────────────────────────────────────
    trainer.ae.scale_biases(norm_factor)
    t.save(
        {k: v.cpu() for k, v in trainer.ae.state_dict().items()},
        save_path / "ae.pt",
    )
    trainer.ae.scale_biases(1.0 / norm_factor)

    # Final log row
    act_final = next(act_buffer)
    log_step(csv_writer, csv_file, trainer, act_final.to(dtype=t.bfloat16), steps, t0, norm_factor)
    csv_file.close()

    t.save(act_buffer.token_freq, save_path / "token_freq.pt")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed / 3600:.2f} h")
    print(f"  ae.pt       → {save_path / 'ae.pt'}")
    print(f"  loss_log    → {csv_path}")
    print(f"  config      → {save_path / 'config.json'}")


if __name__ == "__main__":
    main()
