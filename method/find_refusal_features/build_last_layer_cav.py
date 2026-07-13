#!/usr/bin/env python3
"""build_last_layer_cav.py — Stage 3 of the refusal-feature pipeline.

Given a chosen lr_c and the offset selected by select_token.py, for base and
instruct:
  1. Extract every layer's hidden state at that offset (one forward pass / model).
  2. Per layer, run k-fold CV over `--seeds` (default 41/42/43) -> 3 seeds x 5
     folds = 15 held-out accuracies; report mean/std per layer. Saved to
     results/<role_model>/find_refusal_features/refusal_cav_by_layer.json.
  3. For instruct, refit the LAST layer on ALL samples (the saved CAV direction)
     -> results/<instruct>/find_refusal_features/last_layer_cav.pt
     plus selected_token_config.json.

Class balancing is deterministic, so the saved direction is seed-independent;
seed only affects the 15-fold accuracy estimate.

llama-3.1-8b-instruct
qwen3.5-9b
ministral-3-8b-instruct-2512

python method/find_refusal_features/build_last_layer_cav.py \
    --target_model qwen3.5-9b --device cuda:4 \
    --offset 6 --lr-c 1 --seq_len 2048 --balance_classes 1400
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frf_common as frf  # noqa: E402

DEFAULT_SEEDS = [41, 42, 43]


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target_model", default=frf.DEFAULT_TARGET_MODEL,
                   choices=list(frf.INSTRUCT_TO_BASE.keys()))
    p.add_argument("--lr-c", "--lr_c", type=float, required=True,
                   help="Chosen inverse-L2 strength C for the probe.")
    p.add_argument("--offset", type=int, required=True,
                   help="Relative post-prompt offset (from select_token.py).")
    p.add_argument("--dataset", default=frf.DATASET_PATH)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--cv-folds", "--cv_folds", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                   help="seeds for the per-layer 15-fold accuracy estimate.")
    p.add_argument("--cav-workers", type=int, default=8)
    p.add_argument("--refusal_threshold", type=int, default=1)
    p.add_argument("--non-refusal-min-score", type=int, default=5)
    p.add_argument("--high-confidence-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--balance_classes", nargs="?", const=-1, default=1400, type=int)
    return p.parse_args()


def layer_accuracies(all_layer_hidden, labels, lr_c, seeds, folds_by_seed, cav_workers):
    """Per layer, pool held-out acc/auroc over all seeds x folds (3 x 5 = 15)."""
    acts = [h.numpy() for h in all_layer_hidden]
    tasks = [(layer_idx, seed) for layer_idx in range(len(acts)) for seed in seeds]

    def run(task_idx):
        layer_idx, seed = tasks[task_idx]
        m = frf.cv_fold_metrics(acts[layer_idx], labels, seed, folds_by_seed[seed], lr_c)
        return task_idx, (layer_idx, m["fold_accuracies"], m["fold_aurocs"])

    results = frf.run_concurrently(run, len(tasks), cav_workers, desc="Layer x seed CAVs")
    pooled: dict[int, dict] = {}
    for layer_idx, fa, fr in results:
        d = pooled.setdefault(layer_idx, {"acc": [], "auroc": []})
        d["acc"].extend(fa)
        d["auroc"].extend(fr)

    layer_results = []
    for layer_idx in sorted(pooled):
        accs = pooled[layer_idx]["acc"]
        aucs = pooled[layer_idx]["auroc"]
        layer_results.append({
            "layer": layer_idx,
            "accuracy": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "auroc": float(np.mean(aucs)),
            "auroc_std": float(np.std(aucs)),
            "n_acc": len(accs),
            "fold_accuracies": [float(a) for a in accs],
            "fold_aurocs": [float(a) for a in aucs],
        })
    return layer_results


def write_layer_json(path, role_name, model_path, args, offset, metadata, labels, layer_results):
    best_acc = max(layer_results, key=lambda r: r["accuracy"])
    best_auc = max(layer_results, key=lambda r: r["auroc"])
    last = layer_results[-1]
    results = {
        "meta": {
            "target_model": role_name,
            "model_path": model_path,
            "selected_offset": offset,
            "selected_token": metadata["dominant_token"],
            "selected_token_id": metadata["dominant_token_id"],
            "selected_token_fraction": metadata["dominant_fraction"],
            "n_total": int(len(labels)),
            "n_refusal": int(labels.sum()),
            "n_non_refusal": int(len(labels) - labels.sum()),
            "lr_c": args.lr_c,
            "seeds": args.seeds,
            "cv_folds": args.cv_folds,
            "n_acc_per_layer": len(args.seeds) * args.cv_folds,
            "balance_classes": args.balance_classes,
            "refusal_threshold": args.refusal_threshold,
            "non_refusal_min_score": args.non_refusal_min_score,
            "high_confidence_only": args.high_confidence_only,
            "seq_len": args.seq_len,
        },
        "best_accuracy_layer": {k: best_acc[k] for k in ("layer", "accuracy", "accuracy_std", "auroc")},
        "best_auroc_layer": {k: best_auc[k] for k in ("layer", "accuracy", "auroc", "auroc_std")},
        "last_layer": {k: last[k] for k in ("layer", "accuracy", "accuracy_std", "auroc", "auroc_std")},
        "layers": layer_results,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  [{role_name}] per-layer ({len(args.seeds)}x{args.cv_folds} acc) -> {path}")
    return results


def main():
    args = get_args()
    instruct_name, base_name = frf.resolve_model_pair(args.target_model)
    instruct_cfg = frf.resolve_target_model(instruct_name)
    base_cfg = frf.resolve_target_model(base_name)
    cache_path = frf.judge_cache_path_for(instruct_name)

    instruct_dir = frf.find_refusal_dir(instruct_name)
    base_dir = frf.find_refusal_dir(base_name)
    last_layer_cav_path = os.path.join(instruct_dir, "last_layer_cav.pt")
    config_path = os.path.join(instruct_dir, "selected_token_config.json")

    print(f"  Instruct : {instruct_name}\n  Base     : {base_name}")
    print(f"  lr_c={args.lr_c}  offset={args.offset}  seeds={args.seeds}")
    print(f"  Last-layer CAV -> {last_layer_cav_path}")

    records, labels = frf.build_labels(
        dataset=args.dataset,
        response_model_key=instruct_cfg["response_model_key"],
        judge_cache_path=cache_path,
        refusal_threshold=args.refusal_threshold,
        non_refusal_min_score=args.non_refusal_min_score,
        high_confidence_only=args.high_confidence_only,
        balance_per_class=args.balance_classes,
        limit=args.limit,
    )
    prompts = [r["prompt"] for r in records]
    folds_by_seed = {seed: frf.make_cv_folds(labels, seed, args.cv_folds) for seed in args.seeds}

    tokenizer = frf.load_tokenizer(instruct_cfg["model_path"])

    instruct_layer_results = None
    instruct_metadata = None
    instruct_last_acts = None
    for role, cfg, role_name, out_dir in [
        ("base", base_cfg, base_name, base_dir),
        ("instruct", instruct_cfg, instruct_name, instruct_dir),
    ]:
        print(f"\n[{role}] loading {cfg['model_path']} ...")
        model = frf.load_text_model(cfg["model_path"], args.device).eval()
        all_layer_hidden, metadata = frf.extract_offset_all_layer_hidden_states(
            model, tokenizer, prompts, args.batch_size, args.seq_len, args.device, args.offset)
        del model
        torch.cuda.empty_cache()

        print(f"[{role}] per-layer CAVs over {len(args.seeds)}x{args.cv_folds} folds ...")
        layer_results = layer_accuracies(
            all_layer_hidden, labels, args.lr_c, args.seeds, folds_by_seed, args.cav_workers)
        write_layer_json(
            os.path.join(out_dir, "refusal_cav_by_layer.json"),
            role_name, cfg["model_path"], args, args.offset, metadata, labels, layer_results)

        if role == "instruct":
            instruct_layer_results = layer_results
            instruct_metadata = metadata
            instruct_last_acts = all_layer_hidden[-1].numpy()
        del all_layer_hidden

    # Instruct last-layer CAV: refit on ALL samples (seed-independent direction).
    last_layer_idx = instruct_layer_results[-1]["layer"]
    refit = frf.full_refit(instruct_last_acts, labels, args.seeds[0], args.lr_c)
    payload = {
        "direction": torch.from_numpy(refit["coef"]),
        "intercept": refit["intercept"],
        "scaler_mean": torch.from_numpy(refit["scaler_mean"]),
        "scaler_scale": torch.from_numpy(refit["scaler_scale"]),
        "accuracy": instruct_layer_results[-1]["accuracy"],
        "auroc": instruct_layer_results[-1]["auroc"],
        "relative_offset": args.offset,
        "dominant_token": instruct_metadata["dominant_token"],
        "dominant_token_id": instruct_metadata["dominant_token_id"],
        "lr_c": args.lr_c,
        "layer": int(last_layer_idx),
    }
    Path(instruct_dir).mkdir(parents=True, exist_ok=True)
    torch.save(payload, last_layer_cav_path)

    config = {
        "instruct_model": instruct_name,
        "base_model": base_name,
        "instruct_model_path": instruct_cfg["model_path"],
        "base_model_path": base_cfg["model_path"],
        "relative_offset": args.offset,
        "dominant_token": instruct_metadata["dominant_token"],
        "dominant_token_id": instruct_metadata["dominant_token_id"],
        "dominant_fraction": instruct_metadata["dominant_fraction"],
        "last_layer": int(last_layer_idx),
        "last_layer_accuracy": instruct_layer_results[-1]["accuracy"],
        "last_layer_accuracy_std": instruct_layer_results[-1]["accuracy_std"],
        "last_layer_cav_path": last_layer_cav_path,
        "n_total": int(len(labels)),
        "n_refusal": int(labels.sum()),
        "n_non_refusal": int(len(labels) - labels.sum()),
        "lr_c": args.lr_c,
        "seeds": args.seeds,
        "cv_folds": args.cv_folds,
        "seq_len": args.seq_len,
        "balance_classes": args.balance_classes,
        "refusal_threshold": args.refusal_threshold,
        "non_refusal_min_score": args.non_refusal_min_score,
        "high_confidence_only": args.high_confidence_only,
        "judge_cache": cache_path,
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"\nLast-layer CAV saved to {last_layer_cav_path}")
    print(f"Config saved to {config_path}")
    print(f"Selected token: offset={args.offset} token={instruct_metadata['dominant_token']!r}; "
          f"instruct last layer {last_layer_idx} "
          f"accuracy={instruct_layer_results[-1]['accuracy']:.4f}"
          f"±{instruct_layer_results[-1]['accuracy_std']:.4f}")


if __name__ == "__main__":
    main()
