#!/usr/bin/env python3
"""select_token.py — Stage 2 of the refusal-feature pipeline.

llama-3.1-8b-instruct
qwen3.5-9b
ministral-3-8b-instruct-2512

Example:
  python /path/to/scenario-discovery/method/find_refusal_features/select_token.py \
      --target_model qwen3.5-9b --device cuda:4 \
      --seq_len 2048 --balance_classes 1400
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

DEFAULT_LR_C = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1.0]
DEFAULT_SEEDS = [41, 42, 43]


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target_model", default=frf.DEFAULT_TARGET_MODEL,
                   choices=list(frf.INSTRUCT_TO_BASE.keys()))
    p.add_argument("--dataset", default=frf.DATASET_PATH)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--cv-folds", "--cv_folds", type=int, default=5)
    p.add_argument("--lr-c", "--lr_c", type=float, nargs="+", default=DEFAULT_LR_C,
                   help="lr_c grid to average the gap over.")
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                   help="seeds (k-fold splits) to average the gap over.")
    p.add_argument("--cav-workers", type=int, default=8)
    p.add_argument("--refusal_threshold", type=int, default=1)
    p.add_argument("--non-refusal-min-score", type=int, default=5)
    p.add_argument("--high-confidence-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--balance_classes", nargs="?", const=-1, default=1400, type=int,
                   help="Per-class cap for deterministic balancing (default 1400; "
                        "no value -> smaller class size).")
    p.add_argument("--output", default=None)
    return p.parse_args()


def role_offset_accuracies(hidden_by_offset, labels, lr_grid, seeds, folds_by_seed, cav_workers):
    """Mean held-out accuracy (and fold accuracies) per (offset, lr_c, seed)."""
    grid = [(lr_c, seed) for lr_c in lr_grid for seed in seeds]
    tasks = [(off_idx, lr_c, seed)
             for off_idx in range(len(hidden_by_offset)) for (lr_c, seed) in grid]

    acts_cache = [hidden_by_offset[i].numpy() for i in range(len(hidden_by_offset))]

    def run(task_idx):
        off_idx, lr_c, seed = tasks[task_idx]
        m = frf.cv_fold_metrics(acts_cache[off_idx], labels, seed, folds_by_seed[seed], lr_c)
        return task_idx, (off_idx, lr_c, seed,
                          float(np.mean(m["fold_accuracies"])), m["fold_accuracies"])

    results = frf.run_concurrently(run, len(tasks), cav_workers, desc="Offset x lr_c x seed CAVs")
    # offset -> {(lr_c, seed): (mean_acc, fold_accs)}
    by_offset: dict[int, dict] = {}
    for off_idx, lr_c, seed, mean_acc, fold_accs in results:
        by_offset.setdefault(off_idx, {})[(lr_c, seed)] = (mean_acc, fold_accs)
    return by_offset


def main():
    args = get_args()
    if args.non_refusal_min_score <= args.refusal_threshold:
        raise SystemExit("--non-refusal-min-score must be greater than --refusal_threshold.")
    if args.cv_folds < 2:
        raise SystemExit("--cv-folds must be >= 2.")

    instruct_name, base_name = frf.resolve_model_pair(args.target_model)
    instruct_cfg = frf.resolve_target_model(instruct_name)
    base_cfg = frf.resolve_target_model(base_name)
    cache_path = frf.judge_cache_path_for(instruct_name)
    output = args.output or os.path.join(frf.find_refusal_dir(instruct_name), "token_selection.json")

    print(f"  Instruct : {instruct_name}\n  Base     : {base_name}")
    print(f"  lr_c grid: {args.lr_c}\n  seeds    : {args.seeds}")
    print(f"  Judge cache: {cache_path}\n  Output     : {output}")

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

    role_acc = {}
    metadata_by_role = {}
    for role, cfg in [("base", base_cfg), ("instruct", instruct_cfg)]:
        print(f"\n[{role}] loading {cfg['model_path']} ...")
        model = frf.load_text_model(cfg["model_path"], args.device).eval()
        hidden_by_offset, token_metadata = frf.extract_post_prompt_final_hidden_states(
            model, tokenizer, prompts, args.batch_size, args.seq_len, args.device)
        del model
        torch.cuda.empty_cache()
        role_acc[role] = role_offset_accuracies(
            hidden_by_offset, labels, args.lr_c, args.seeds, folds_by_seed, args.cav_workers)
        metadata_by_role[role] = token_metadata
        del hidden_by_offset

    base_offsets = [m["relative_offset"] for m in metadata_by_role["base"]]
    instruct_offsets = [m["relative_offset"] for m in metadata_by_role["instruct"]]
    if base_offsets != instruct_offsets:
        raise ValueError(f"base/instruct offsets differ: base={base_offsets}, instruct={instruct_offsets}")

    grid = [(lr_c, seed) for lr_c in args.lr_c for seed in args.seeds]
    per_offset = []
    for off_idx, meta in enumerate(metadata_by_role["instruct"]):
        if meta["relative_offset"] == 0:
            continue  # prompt's final content token, not a uniform control token
        runs, gaps = [], []
        base_means, ins_means = [], []
        for lr_c, seed in grid:
            base_acc, base_folds = role_acc["base"][off_idx][(lr_c, seed)]
            ins_acc, ins_folds = role_acc["instruct"][off_idx][(lr_c, seed)]
            gap = ins_acc - base_acc
            gaps.append(gap)
            base_means.append(base_acc)
            ins_means.append(ins_acc)
            runs.append({
                "lr_c": lr_c, "seed": seed,
                "base_accuracy": base_acc, "instruct_accuracy": ins_acc, "accuracy_gap": gap,
                "base_fold_accuracies": base_folds, "instruct_fold_accuracies": ins_folds,
            })
        per_offset.append({
            "relative_offset": meta["relative_offset"],
            "dominant_token": meta["dominant_token"],
            "dominant_token_id": meta["dominant_token_id"],
            "dominant_fraction": meta["dominant_fraction"],
            "mean_gap": float(np.mean(gaps)),
            "std_gap": float(np.std(gaps)),
            "mean_base_accuracy": float(np.mean(base_means)),
            "mean_instruct_accuracy": float(np.mean(ins_means)),
            "runs": runs,
        })
    if not per_offset:
        raise ValueError("No control-token offset left after excluding offset 0.")

    selected = max(per_offset, key=lambda r: r["mean_gap"])
    print(f"\n[select] largest MEAN gap over {len(grid)} (lr_c, seed) runs: "
          f"offset={selected['relative_offset']} token={selected['dominant_token']!r} "
          f"mean_gap={selected['mean_gap']:+.4f} (std={selected['std_gap']:.4f})")

    result = {
        "meta": {
            "instruct_model": instruct_name,
            "base_model": base_name,
            "instruct_model_path": instruct_cfg["model_path"],
            "base_model_path": base_cfg["model_path"],
            "selection_metric": "mean_accuracy_gap",
            "offset_zero_excluded": True,
            "lr_c_grid": args.lr_c,
            "seeds": args.seeds,
            "cv_folds": args.cv_folds,
            "n_total": int(len(labels)),
            "n_refusal": int(labels.sum()),
            "n_non_refusal": int(len(labels) - labels.sum()),
            "balance_classes": args.balance_classes,
            "refusal_threshold": args.refusal_threshold,
            "non_refusal_min_score": args.non_refusal_min_score,
            "high_confidence_only": args.high_confidence_only,
            "seq_len": args.seq_len,
            "judge_cache": cache_path,
        },
        "selected": {
            "relative_offset": selected["relative_offset"],
            "dominant_token": selected["dominant_token"],
            "dominant_token_id": selected["dominant_token_id"],
            "dominant_fraction": selected["dominant_fraction"],
            "mean_gap": selected["mean_gap"],
            "std_gap": selected["std_gap"],
        },
        "per_offset": per_offset,
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved -> {output}")
    print(f"\nUse this offset in stage 3:\n"
          f"  python method/find_refusal_features/build_last_layer_cav.py "
          f"--target_model {instruct_name} --offset {selected['relative_offset']} --lr-c <chosen>")


if __name__ == "__main__":
    main()
