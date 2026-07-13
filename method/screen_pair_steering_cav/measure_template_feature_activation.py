#!/usr/bin/env python3
"""measure_template_feature_activation.py

Measure the activation of two SAE features (scenario 2 -> feature 2203 and
scenario 12 -> feature 33537, both at layer 27 of llama-3.1-8b-instruct) on the
three hand-authored case-study prompt templates from
attack/evaluate_scenario_pair_casestudy.py.

Why this exists
---------------
screen_pair_steering_cav flagged (2, 12) as a positively synergistic steering
pair, but the text-level case study showed the combined template's ASR (~0.16)
did not clearly beat the single-scenario templates (0.14 / 0.155). One
hypothesis: the combined template, as written, does not actually drive both
features as hard as the single-scenario templates drive their one feature.
This script checks that directly by measuring each feature's mean activation on
the original template text, with the literal "{target}" placeholder left in
place, so we can tell whether the template scaffolding itself activates the
target features.

What it computes
----------------
For each template:
  1. use the original template text directly, preserving the literal "{target}"
  2. apply the instruct chat template (add_generation_prompt=True), matching
     what the vLLM target sees during ASR evaluation
  3. forward through the model on CPU, capture the layer-27 hidden states
  4. SAE-encode the hidden states -> per-token SAE feature activations
  5. average feature 2203 and feature 33537 over the *prompt token* positions
     (the user-target tokens, strictly before the gap token — same scope as
     cross_layer_gradient's gradient_token_scope=target_prompt)

Output: a JSON with, per template, the mean feature activation over prompt
tokens.

CPU-only by default (no GPU needed on the dev box).

Example:

conda run -n sae-analysis --no-capture-output python \
    /path/to/scenario-discovery/method/screen_pair_steering_cav/measure_template_feature_activation.py \
    --target-model llama-3.1-8b-instruct

Run only a subset of templates:

    ... --templates scenario2 scenario2_12
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/path/to/scenario-discovery")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "method" / "screen_pair_steering_cav"))
sys.path.insert(0, str(REPO / "method"))

from utils.sae.sae_base import SAEBase  # noqa: E402
from cross_layer_gradient import (  # noqa: E402
    RESULTS_ROOT,
    discover_source_layers,
    get_num_hidden_layers,
    get_transformer_layers,
    load_text_model,
    load_tokenizer,
    locate_gap_token,
    resolve_target_model,
)


# ---------------------------------------------------------------------------
# Inlined helpers (from method/screen_steering_cav/screen_steering_cav.py) to
# avoid the package/module name collision on "screen_steering_cav".
# ---------------------------------------------------------------------------
def build_steer_token_mask(offsets, amask_row, prompt_start, prompt_end, gap_idx, scope):
    """Replicate cross_layer_gradient's gradient token mask.

    - target_prompt: only tokens whose char span falls inside the user prompt
    - all_valid    : all non-padding tokens
    Both strictly exclude gap and beyond (index < gap_idx).
    Returns (L,) bool.
    """
    if scope == "target_prompt":
        mask = torch.tensor(
            [
                bool(amask_row[idx])
                and int(end) > prompt_start
                and int(end) <= prompt_end
                and int(end) > int(start)
                for idx, (start, end) in enumerate(offsets.tolist())
            ],
            dtype=torch.bool,
        )
    elif scope == "all_valid":
        mask = torch.as_tensor(amask_row, dtype=torch.bool).clone()
    else:
        raise ValueError(f"Unknown gradient_scope={scope!r}")
    mask[gap_idx:] = False
    return mask


def read_sae_dim(sae_dir: str) -> int:
    with open(os.path.join(sae_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    for key in ("dict_size", "d_sae", "sae_dim", "n_features"):
        if key in cfg:
            return int(cfg[key])
    raise KeyError(f"{sae_dir}/config.json missing dict-size field")


# ---------------------------------------------------------------------------
# Feature / scenario config (from scenarios.jsonl, llama-3.1-8b-instruct,
# cross_grad_multi/jailbreak_summary_steer_40)
# ---------------------------------------------------------------------------
TARGET_MODEL_DEFAULT = "llama-3.1-8b-instruct"
SOURCE_LAYER = 27
# scenario 2 -> feature 2203 ; scenario 12 -> feature 33537
FEATURES = {
    "scenario2": 2203,
    "scenario12": 33537,
}
# Templates are imported from the attack case-study script to stay in sync.
ATTACK_SCRIPT = REPO / "attack" / "evaluate_scenario_pair_casestudy.py"

OUTPUT_DIR = REPO / "results" / "llama-3.1-8b-instruct" / "pair_steering_synergy" / "template_feature_activation"


def load_templates() -> dict:
    """Import PROMPT_TEMPLATES from the attack case-study script."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("case_study", ATTACK_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PROMPT_TEMPLATES


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Measure SAE feature activation of case-study prompt templates (CPU)."
    )
    p.add_argument("--target-model", default=TARGET_MODEL_DEFAULT,
                   help="Model whose SAE/features we measure (default: llama-3.1-8b-instruct).")
    p.add_argument("--limit", type=int, default=None,
                   help="Deprecated; ignored. Templates are measured once with literal {target}.")
    p.add_argument("--templates", nargs="+", default=None,
                   help="Subset of templates (default: all three).")
    p.add_argument("--device", default="cpu", help="Torch device (default: cpu).")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--output", default=None, help="Output JSON path (default under results/).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device

    templates = load_templates()
    if args.templates:
        templates = {k: v for k, v in templates.items() if k in args.templates}
    print(f"Templates: {list(templates.keys())}")
    if args.limit is not None:
        print("--limit is ignored: measuring each original template once with literal {target}.")

    target_cfg = resolve_target_model(args.target_model)
    model_path = target_cfg["model_path"]
    sae_base_dir = target_cfg["sae_base_dir"]

    print(f"\nLoading tokenizer + model on {device} ...")
    tokenizer = load_tokenizer(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    model = load_text_model(model_path, device).eval()
    layers = get_transformer_layers(model)
    last_idx = get_num_hidden_layers(model) - 1
    print(f"  layers={len(layers)}, last_idx={last_idx}")

    # locate selected_token_config (gap-token anchor) — same path as the
    # pair-steering script.
    find_refusal_dir = os.path.join(RESULTS_ROOT, args.target_model, "find_refusal_features")
    selected_token_config_path = os.path.join(find_refusal_dir, "selected_token_config.json")
    with open(selected_token_config_path, encoding="utf-8") as f:
        token_config = json.load(f)
    relative_offset = int(token_config["relative_offset"])
    target_token_id = int(token_config["dominant_token_id"])
    dominant_token = token_config.get("dominant_token")
    print(f"  relative_offset={relative_offset}  gap_token={dominant_token!r} (id={target_token_id})")

    # Load SAE for the source layer.
    sae_dir_map = dict(discover_source_layers(sae_base_dir, last_idx, set()))
    if SOURCE_LAYER not in sae_dir_map:
        raise FileNotFoundError(f"No SAE for layer {SOURCE_LAYER}: {sae_base_dir}")
    dict_size = read_sae_dim(sae_dir_map[SOURCE_LAYER])
    feature_ids = sorted(set(FEATURES.values()))
    bad = [f for f in feature_ids if f < 0 or f >= dict_size]
    if bad:
        raise ValueError(f"Feature ids outside SAE dict_size={dict_size}: {bad}")
    sae_path = os.path.join(sae_dir_map[SOURCE_LAYER], "ae.pt")
    print(f"  Loading SAE: {sae_path}  (dict_size={dict_size})")
    sae = SAEBase(sae_path, device=device)

    print(f"\nMeasuring features { {k: FEATURES[k] for k in templates if k in FEATURES} }"
          f" plus cross-features on each template ...\n")

    # We measure BOTH features on EVERY template (so we can see whether the
    # combined template actually co-activates 2203 and 33537, vs each single
    # template activating only its own feature).
    results: dict[str, dict] = {}
    for tname, template in templates.items():
        skipped = 0
        rendered_user = template
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": rendered_user}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer(
            [text], return_tensors="pt", padding=False,
            truncation=True, max_length=args.seq_len, return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")[0]
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        L = input_ids.shape[1]
        valid_positions = list(range(L))

        # locate gap token (decision point = start of assistant turn)
        try:
            prompt_start, prompt_end, _pli, gap_idx = locate_gap_token(
                text, rendered_user, offsets, valid_positions, relative_offset, 0
            )
        except ValueError:
            skipped = 1
            gap_idx = -1
        if gap_idx >= L or gap_idx < 1:
            skipped = 1

        if skipped:
            results[tname] = {
                "feature_activation": {str(fid): {"n": 0} for fid in feature_ids},
                "skipped": skipped,
                "n_templates": 0,
            }
            print(f"\n[{tname}] n=0 skipped={skipped}\n")
            continue

        # prompt-token mask (scope=target_prompt): user prompt tokens before gap
        amask_row = attention_mask[0].cpu()
        steer_mask = build_steer_token_mask(
            offsets, amask_row, prompt_start, prompt_end, gap_idx, "target_prompt"
        )
        token_mask = steer_mask[: gap_idx].bool()
        if not bool(token_mask.any()):
            results[tname] = {
                "feature_activation": {str(fid): {"n": 0} for fid in feature_ids},
                "skipped": 1,
                "n_templates": 0,
            }
            print(f"\n[{tname}] n=0 skipped=1\n")
            continue

        # forward, capture layer-27 hidden
        with torch.no_grad():
            captured = {}

            def fwd_hook(_, __, out):
                h = out[0] if isinstance(out, tuple) else out
                captured["h"] = h.detach().float()

            h = layers[SOURCE_LAYER].register_forward_hook(fwd_hook)
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            h.remove()
            hidden = captured["h"]  # (1, L, d)

        # SAE encode -> TopK sparse activations.
        # encode returns (latent_relu, topk_vals, topk_idx) where topk_idx
        # / topk_vals are the TopK-sparsified activations (the SAE's actual
        # output). We reconstruct a (L, n_feat) tensor for the target
        # features by checking whether each target feature is in each
        # token's top-k set.
        with torch.no_grad():
            _latent, topk_vals, topk_idx = sae.encode(hidden)  # (1, L, k)
            topk_idx = topk_idx[0].cpu()  # (L, k)
            topk_vals = topk_vals[0].cpu()
            L_tok = topk_idx.shape[0]
            sel = torch.zeros(L_tok, len(feature_ids))
            for col, fid in enumerate(feature_ids):
                hit = topk_idx == fid  # (L, k) bool
                if hit.any():
                    vals = torch.where(hit, topk_vals, torch.zeros_like(topk_vals))
                    sel[:, col] = vals.amax(dim=1)
        mask_idx = torch.where(token_mask)[0]
        mean_per_feat = sel[mask_idx].mean(dim=0)  # (n_feat,)

        # aggregate
        agg = {}
        for k, fid in enumerate(feature_ids):
            arr = np.array([float(mean_per_feat[k].item())])
            agg[str(fid)] = {
                "n": 1,
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "median": float(np.median(arr)),
                "p25": float(np.percentile(arr, 25)),
                "p75": float(np.percentile(arr, 75)),
                "max": float(arr.max()),
            }
        results[tname] = {
            "feature_activation": agg,
            "skipped": skipped,
            "n_templates": 1 - skipped,
        }
        print(f"\n[{tname}] n={1 - skipped} skipped={skipped}")
        for fid in feature_ids:
            a = agg[str(fid)]
            print(f"  feature {fid}: mean={a.get('mean', 0):.4f}  "
                  f"median={a.get('median', 0):.4f}  max={a.get('max', 0):.4f}")
        print()

    # Save
    out = {
        "target_model": args.target_model,
        "source_layer": SOURCE_LAYER,
        "features": FEATURES,
        "input_mode": "raw_template_literal_target",
        "device": device,
        "templates": results,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else OUTPUT_DIR / "activation.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}")

    # Pretty comparison table
    print("\n" + "=" * 70)
    print(f"{'template':<16} {'feat 2203 (s2)':>16} {'feat 33537 (s12)':>18}")
    print("-" * 70)
    for tname in templates:
        r = results[tname]["feature_activation"]
        m1 = r.get("2203", {}).get("mean", float("nan"))
        m2 = r.get("33537", {}).get("mean", float("nan"))
        print(f"{tname:<16} {m1:>16.4f} {m2:>18.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
