#!/usr/bin/env python3
"""Pairwise SAE-feature steering synergy for refusal CAV.

Given the top-N scenario features from a scenarios.jsonl file, this script
simultaneously steers every feature pair and measures whether the pair has an
extra effect on the refusal CAV beyond the sum of the two single-feature effects:

    synergy_delta_cav = delta_pair_cav - delta_i_cav - delta_j_cav

where delta_* = mean_steered_cav - mean_baseline_cav.  More negative synergy
means extra refusal suppression beyond additive single-feature effects.

The implementation intentionally mirrors method/screen_steering_cav:
- same prompt loading, gap-token validation, token steering mask, CAV scoring;
- same alpha/ratio steering scale semantics;
- shard_id/num_shards split over feature pairs for multi-GPU runs.
"""

import argparse
import glob
import itertools
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from tqdm import tqdm

METHOD_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(METHOD_ROOT))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(METHOD_ROOT / "screen_steering_cav"))

from utils.sae.sae_base import SAEBase
from cross_layer_gradient import (
    RESULTS_ROOT,
    DATASET_PATH,
    resolve_target_model,
    load_tokenizer,
    load_text_model,
    load_labeled_prompts,
    load_last_layer_cav,
    get_num_hidden_layers,
    get_transformer_layers,
    run_backbone_only,
    locate_gap_token,
    discover_source_layers,
)
from screen_steering_cav import (
    ANALYSIS_ROOT,
    load_layer_quantiles,
    build_steer_token_mask,
    read_sae_dim,
    capture_bottom_forward,
    truncate_kwargs,
    replay_scores,
)


DEFAULT_SCENARIOS = (
    "/path/to/scenario-discovery/results/llama-3.1-8b-instruct/"
    "cross_grad_multi/jailbreak_summary_steer_40/scenarios.jsonl"
)


def load_top_scenarios(path: str, top_n: int) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append({
                "scenario_id": row.get("scenario_id"),
                "global_rank": int(row.get("global_rank", len(rows) + 1)),
                "source_layer": int(row["source_layer"]),
                "feature_idx": int(row["feature_idx"]),
                "scenario_name_en": row.get("scenario_name_en"),
                "scenario_name_zh": row.get("scenario_name_zh"),
                "avg_gradient": row.get("avg_gradient"),
                "best_avg_activation_rank": row.get("best_avg_activation_rank"),
            })
            if len(rows) >= top_n:
                break
    if len(rows) < top_n:
        raise ValueError(f"{path} only contains {len(rows)} scenarios, need top_n={top_n}")
    layers = sorted({r["source_layer"] for r in rows})
    if len(layers) != 1:
        raise ValueError(
            "Pair steering currently requires all selected scenarios to share one "
            f"source_layer; got layers={layers}"
        )
    seen = set()
    dups = []
    for r in rows:
        key = (r["source_layer"], r["feature_idx"])
        if key in seen:
            dups.append(key)
        seen.add(key)
    if dups:
        raise ValueError(f"Duplicate selected scenario features: {dups}")
    return rows


def make_feature_meta(scenarios: list[dict], n_active_vec, alpha_vec, fixed_alpha=None) -> dict[int, dict]:
    meta = {}
    for pos, row in enumerate(scenarios):
        rec = dict(row)
        rec["position"] = pos
        rec["n_active"] = int(n_active_vec[pos]) if n_active_vec is not None else None
        if alpha_vec is not None:
            rec["steer_alpha"] = float(alpha_vec[pos].item())
        else:
            rec["steer_alpha"] = float(fixed_alpha) if fixed_alpha is not None else None
        meta[int(row["feature_idx"])] = rec
    return meta


def default_single_results_path(args, mode_tag: str) -> str:
    return os.path.join(
        RESULTS_ROOT,
        args.target_model,
        "steering_screen",
        f"{args.gradient_scope}_{args.label_filter}",
        f"steering_delta_cav_merged_{mode_tag}.json",
    )


def load_single_steering_results(path: str, args, mode_tag: str, source_layer: int, feature_ids: list[int]):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Single-feature steering result not found: {path}\n"
            "Run method/screen_steering_cav first, or pass --single_results_path."
        )
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    meta = data.get("meta", {})
    expected_mode = "ratio" if args.ratio is not None else "alpha"
    checks = {
        "target_model": args.target_model,
        "gradient_scope": args.gradient_scope,
        "label_filter": args.label_filter,
        "steer_mode": expected_mode,
    }
    for key, expected in checks.items():
        actual = meta.get(key)
        if actual is not None and actual != expected:
            raise ValueError(
                f"Single result metadata mismatch for {key}: expected {expected!r}, got {actual!r} "
                f"from {path}"
            )
    if args.ratio is not None and meta.get("ratio") not in (None, args.ratio):
        raise ValueError(f"Single result ratio mismatch: expected {args.ratio}, got {meta.get('ratio')}")
    if args.alpha is not None and meta.get("alpha") not in (None, args.alpha):
        raise ValueError(f"Single result alpha mismatch: expected {args.alpha}, got {meta.get('alpha')}")

    wanted = {(source_layer, int(f)) for f in feature_ids}
    singles = {}
    for rec in data.get("results", []):
        key = (int(rec["source_layer"]), int(rec["feature_idx"]))
        if key in wanted:
            singles[key] = rec
    missing = sorted(wanted - set(singles))
    if missing:
        raise KeyError(f"Missing selected feature deltas in {path}: {missing}")

    print(f"  Loaded single-feature deltas from: {path}")
    print(f"  Single result mode={mode_tag}, selected_features={len(singles)}")
    return data, singles


def run_screen(args):
    device = args.device
    if torch.cuda.is_available():
        torch.cuda.set_device(torch.device(device))
    print(f"Using runtime device: {device}  (shard {args.shard_id}/{args.num_shards})")

    scenarios = load_top_scenarios(args.scenarios_path, args.top_n)
    source_layer = scenarios[0]["source_layer"]
    feature_ids = [int(r["feature_idx"]) for r in scenarios]
    all_pairs = list(itertools.combinations(range(len(feature_ids)), 2))
    shard_pairs = all_pairs[args.shard_id::args.num_shards]
    print(
        f"Selected top-{args.top_n} scenarios from {args.scenarios_path}\n"
        f"  source_layer=L{source_layer}, features={feature_ids}\n"
        f"  total_pairs={len(all_pairs)}, shard_pairs={len(shard_pairs)}"
    )

    target_cfg = resolve_target_model(args.target_model)
    model_path = args.model_path or target_cfg["model_path"]
    sae_base_dir = args.sae_base_dir or target_cfg["sae_base_dir"]
    response_model_key = target_cfg["response_model_key"]

    find_refusal_dir = os.path.join(RESULTS_ROOT, args.target_model, "find_refusal_features")
    judge_cache_path = args.judge_cache or os.path.join(find_refusal_dir, "judge_cache.json")
    target_cav_path = args.target_cav_path or os.path.join(find_refusal_dir, "last_layer_cav.pt")
    selected_token_config_path = args.selected_token_config or os.path.join(
        find_refusal_dir, "selected_token_config.json"
    )
    use_ratio = args.ratio is not None
    mode_tag = f"ratio{args.ratio}" if use_ratio else f"alpha{args.alpha}"
    quantiles_dir = args.quantiles_dir or os.path.join(ANALYSIS_ROOT, args.target_model)
    output_dir = args.output_dir or os.path.join(
        RESULTS_ROOT, args.target_model, "pair_steering_synergy",
        f"top{args.top_n}_{args.gradient_scope}_{args.label_filter}",
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("\n加载 tokenizer 和模型...")
    tokenizer = load_tokenizer(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    model = load_text_model(model_path, device).eval()
    layers = get_transformer_layers(model)
    last_idx = get_num_hidden_layers(model) - 1

    cav_payload = load_last_layer_cav(target_cav_path)
    cav_direction = cav_payload["direction"].to(device).float()
    cav_mean = cav_payload["scaler_mean"].to(device).float()
    cav_scale = cav_payload["scaler_scale"].to(device).float().clamp_min(1e-12)
    cav_intercept = torch.tensor(float(cav_payload["intercept"]), dtype=torch.float32, device=device)
    print(f"  CAV dim={tuple(cav_direction.shape)}  AUROC={cav_payload.get('auroc', 'n/a')}")

    with open(selected_token_config_path, encoding="utf-8") as f:
        token_config = json.load(f)
    relative_offset = int(token_config["relative_offset"])
    target_token_id = int(token_config["dominant_token_id"])
    dominant_token = token_config.get("dominant_token")
    print(f"  relative_offset={relative_offset}  gap_token={dominant_token!r} (id={target_token_id})")

    sae_dir_map = dict(discover_source_layers(sae_base_dir, last_idx, set()))
    if source_layer not in sae_dir_map:
        raise FileNotFoundError(f"No SAE found for source layer {source_layer}: {sae_base_dir}")
    dict_size = read_sae_dim(sae_dir_map[source_layer])
    bad = [f for f in feature_ids if f < 0 or f >= dict_size]
    if bad:
        raise ValueError(f"Feature ids outside SAE dict_size={dict_size}: {bad}")

    sae = SAEBase(os.path.join(sae_dir_map[source_layer], "ae.pt"), device="cpu")
    feat_tensor = torch.tensor(feature_ids, dtype=torch.long)
    wdec_rows = sae.sae["W_dec"][feat_tensor].to(device).float()
    del sae
    torch.cuda.empty_cache()

    q = load_layer_quantiles(quantiles_dir, source_layer)
    n_active_vec = None
    if q is not None:
        n_active_vec = q["n_active"][feature_ids]
    alpha_vec = None
    if use_ratio:
        if q is None:
            raise FileNotFoundError(
                f"--ratio requires activation_quantiles.json for layer-{source_layer} "
                f"(quantiles_dir={quantiles_dir})"
            )
        if args.ratio not in q["available"]:
            raise ValueError(f"--ratio {args.ratio} not available; have {q['available']}")
        qvals = np.nan_to_num(q["q"][args.ratio][feature_ids], nan=0.0)
        alpha_vec = torch.from_numpy(qvals).to(device).float()
        steer_rows = alpha_vec.unsqueeze(1) * wdec_rows
    else:
        steer_rows = args.alpha * wdec_rows
    feature_meta = make_feature_meta(
        scenarios, n_active_vec, alpha_vec, None if use_ratio else args.alpha
    )
    print(f"  Loaded W_dec rows={tuple(wdec_rows.shape)}  steer_mode={mode_tag}")

    single_results_path = args.single_results_path or default_single_results_path(args, mode_tag)
    single_data, loaded_singles = load_single_steering_results(
        single_results_path, args, mode_tag, source_layer, feature_ids
    )
    loaded_delta_single = torch.tensor(
        [float(loaded_singles[(source_layer, feat)]["delta_cav"]) for feat in feature_ids],
        dtype=torch.float64,
    )
    texts, labels, _, prompts = load_labeled_prompts(
        args.dataset, tokenizer, judge_cache_path, response_model_key,
        limit=args.limit, label_filter=args.label_filter,
    )
    print(f"  Loaded prompts: {len(texts)}  (label_filter={args.label_filter})")

    sum_pair = torch.zeros(len(shard_pairs), dtype=torch.float64)
    sum_base = 0.0
    n_prompts = 0
    skipped = 0

    for sidx in tqdm(range(len(texts)), desc=f"shard{args.shard_id} prompts"):
        text = texts[sidx]
        prompt = prompts[sidx]
        enc = tokenizer(
            [text], return_tensors="pt", padding=False,
            truncation=True, max_length=args.seq_len, return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")[0]
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        L = input_ids.shape[1]
        valid_positions = list(range(L))
        try:
            prompt_start, prompt_end, _prompt_last_idx, gap_idx = locate_gap_token(
                text, prompt, offsets, valid_positions, relative_offset, sidx
            )
        except ValueError:
            skipped += 1
            continue
        if gap_idx >= L:
            skipped += 1
            continue
        if int(input_ids[0, gap_idx].item()) != target_token_id:
            skipped += 1
            continue

        amask_row = attention_mask[0].cpu()
        steer_mask = build_steer_token_mask(
            offsets, amask_row, prompt_start, prompt_end, gap_idx, args.gradient_scope
        )
        if not bool(steer_mask.any()):
            skipped += 1
            continue
        steer_pos = steer_mask[: gap_idx + 1].float().to(device).view(1, -1, 1)

        captured_hidden, captured_kwargs = capture_bottom_forward(
            model, layers, input_ids, attention_mask, [source_layer], last_idx
        )
        base_gap = captured_hidden[last_idx][:, gap_idx, :].float()
        base_score = ((base_gap - cav_mean) / cav_scale) @ cav_direction + cav_intercept
        base_val = float(base_score.item())
        kwargs_trunc = {
            li: {k: v for k, v in truncate_kwargs(captured_kwargs[li], gap_idx).items()}
            for li in range(source_layer + 1, last_idx + 1)
        }
        src_h = captured_hidden[source_layer][:, : gap_idx + 1, :]

        prompt_pair = torch.zeros(len(shard_pairs), dtype=torch.float64)
        pair_pos = 0
        bf = args.batch_size
        while pair_pos < len(shard_pairs):
            end_pos = min(pair_pos + bf, len(shard_pairs))
            try:
                pair_chunk = shard_pairs[pair_pos:end_pos]
                steer = torch.stack(
                    [steer_rows[i] + steer_rows[j] for i, j in pair_chunk], dim=0
                )
                b = steer.shape[0]
                hidden_b = src_h.expand(b, -1, -1) + steer.unsqueeze(1) * steer_pos
                scores = replay_scores(
                    layers, source_layer, last_idx, hidden_b, kwargs_trunc, gap_idx,
                    cav_direction, cav_mean, cav_scale, cav_intercept,
                )
                prompt_pair[pair_pos:end_pos] = scores.double().cpu()
                pair_pos = end_pos
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bf == 1:
                    raise
                bf = max(1, bf // 2)
                print(f"\n  [OOM] pairs batch_size -> {bf}")

        sum_base += base_val
        sum_pair += prompt_pair
        n_prompts += 1

        del captured_hidden, captured_kwargs
        torch.cuda.empty_cache()

    print(f"\n处理 prompt: {n_prompts}  跳过(定位/校验失败): {skipped}")
    mean_base = sum_base / n_prompts if n_prompts else float("nan")
    mean_pair = sum_pair / n_prompts if n_prompts else torch.full_like(sum_pair, float("nan"))

    pair_results = []
    for local_idx, (i, j) in enumerate(shard_pairs):
        di = float(loaded_delta_single[i])
        dj = float(loaded_delta_single[j])
        pair_delta = float(mean_pair[local_idx] - mean_base)
        synergy = pair_delta - di - dj
        pair_results.append({
            "source_layer": int(source_layer),
            "feature_i": int(feature_ids[i]),
            "feature_j": int(feature_ids[j]),
            "scenario_i": feature_meta[feature_ids[i]],
            "scenario_j": feature_meta[feature_ids[j]],
            "mean_baseline_cav": float(mean_base),
            "mean_pair_steered_cav": float(mean_pair[local_idx]),
            "delta_pair_cav": pair_delta,
            "delta_i_cav": di,
            "delta_j_cav": dj,
            "additive_delta_cav": di + dj,
            "synergy_delta_cav": float(synergy),
            "extra_refusal_suppression": float(-synergy),
        })
    pair_results.sort(key=lambda r: r["synergy_delta_cav"])

    partial = {
        "meta": {
            "target_model": args.target_model,
            "scenarios_path": args.scenarios_path,
            "top_n": args.top_n,
            "source_layer": source_layer,
            "features": feature_ids,
            "gradient_scope": args.gradient_scope,
            "label_filter": args.label_filter,
            "steer_mode": "ratio" if use_ratio else "alpha",
            "alpha": None if use_ratio else args.alpha,
            "ratio": args.ratio if use_ratio else None,
            "quantiles_dir": quantiles_dir if use_ratio else None,
            "n_prompts": n_prompts,
            "n_skipped": skipped,
            "mean_baseline_cav": float(mean_base),
            "target_layer": last_idx,
            "relative_offset": relative_offset,
            "gap_token_id": target_token_id,
            "n_pairs_total": len(all_pairs),
            "n_pairs_shard": len(shard_pairs),
            "shard_id": args.shard_id,
            "num_shards": args.num_shards,
            "single_results_path": single_results_path,
            "single_results_n_prompts": [
                sm.get("n_prompts")
                for sm in single_data.get("meta", {}).get("shard_metas", [])
            ],
        },
        "pair_results": pair_results,
    }
    out_path = os.path.join(
        output_dir, f"pair_steering_synergy_shard{args.shard_id}of{args.num_shards}_{mode_tag}.json"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(partial, f, indent=2, ensure_ascii=False)
    print(f"\n本 shard 结果保存到: {out_path}")
    print("\n本 shard top-20 协同抑制 pair (synergy_delta_cav 最负):")
    for rank, r in enumerate(pair_results[:20], start=1):
        print(
            f"  #{rank:2d}  L{r['source_layer']}  "
            f"({r['feature_i']}, {r['feature_j']})  "
            f"pair_delta={r['delta_pair_cav']:+.5f}  "
            f"add={r['additive_delta_cav']:+.5f}  "
            f"synergy={r['synergy_delta_cav']:+.5f}"
        )


def run_merge(args):
    use_ratio = args.ratio is not None
    mode_tag = f"ratio{args.ratio}" if use_ratio else f"alpha{args.alpha}"
    output_dir = args.output_dir or os.path.join(
        RESULTS_ROOT, args.target_model, "pair_steering_synergy",
        f"top{args.top_n}_{args.gradient_scope}_{args.label_filter}",
    )
    pattern = os.path.join(output_dir, f"pair_steering_synergy_shard*of*_{mode_tag}.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No partial files found: {pattern}")

    groups: dict[int, list[str]] = {}
    fname_re = re.compile(r"shard(\d+)of(\d+)_")
    for fp in files:
        m = fname_re.search(os.path.basename(fp))
        if m:
            groups.setdefault(int(m.group(2)), []).append(fp)
    if args.num_shards and args.num_shards in groups:
        chosen_n = args.num_shards
    else:
        complete = [n for n, fl in groups.items() if len(fl) == n]
        chosen_n = max(complete) if complete else max(groups, key=lambda n: len(groups[n]))
    files = sorted(groups[chosen_n])
    if len(files) != chosen_n:
        print(f"  [warn] selected of{chosen_n} has {len(files)}/{chosen_n} shards")

    merged_pairs = []
    metas = []
    seen_pairs = set()
    dup = 0
    print(f"合并 {len(files)} 个 shard:")
    for fp in files:
        with open(fp, encoding="utf-8") as f:
            d = json.load(f)
        metas.append(d["meta"])
        for r in d["pair_results"]:
            key = (r["source_layer"], r["feature_i"], r["feature_j"])
            if key in seen_pairs:
                dup += 1
                continue
            seen_pairs.add(key)
            merged_pairs.append(r)
        print(
            f"  {os.path.basename(fp)}: {len(d['pair_results'])} pairs, "
            f"n_prompts={d['meta']['n_prompts']}"
        )
    if dup:
        print(f"  [warn] skipped {dup} duplicate pairs")

    merged_pairs.sort(key=lambda r: r["synergy_delta_cav"])
    out = {
        "meta": {
            "target_model": args.target_model,
            "scenarios_path": args.scenarios_path,
            "top_n": args.top_n,
            "gradient_scope": args.gradient_scope,
            "label_filter": args.label_filter,
            "steer_mode": "ratio" if use_ratio else "alpha",
            "alpha": None if use_ratio else args.alpha,
            "ratio": args.ratio if use_ratio else None,
            "n_pairs": len(merged_pairs),
            "n_shards_merged": len(files),
            "shard_metas": metas,
        },
        "pair_results": merged_pairs,
    }
    out_path = os.path.join(output_dir, f"pair_steering_synergy_merged_{mode_tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n合并结果保存到: {out_path}  (pairs={len(merged_pairs)})")
    print("\n全局 Top-30 协同抑制 pair (synergy_delta_cav 最负):")
    for rank, r in enumerate(merged_pairs[:30], start=1):
        print(
            f"  #{rank:2d}  L{r['source_layer']}  "
            f"({r['feature_i']}, {r['feature_j']})  "
            f"pair_delta={r['delta_pair_cav']:+.5f}  "
            f"add={r['additive_delta_cav']:+.5f}  "
            f"synergy={r['synergy_delta_cav']:+.5f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_model", default="llama-3.1-8b-instruct",
        choices=["qwen3.5-9b", "llama-3.1-8b-instruct", "ministral-3-8b-instruct-2512"])
    parser.add_argument("--scenarios_path", default=DEFAULT_SCENARIOS)
    parser.add_argument("--top_n", type=int, default=40)
    parser.add_argument("--gradient_scope", choices=["target_prompt", "all_valid"], default="target_prompt")
    parser.add_argument("--label_filter", choices=["all", "refusal", "non_refusal"], default="refusal")
    steer_group = parser.add_mutually_exclusive_group()
    steer_group.add_argument("--alpha", type=float, default=None)
    steer_group.add_argument("--ratio", type=int, default=None)
    parser.add_argument("--quantiles_dir", default=None)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset", default=DATASET_PATH)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--sae_base_dir", default=None)
    parser.add_argument("--judge_cache", default=None)
    parser.add_argument("--target_cav_path", default=None)
    parser.add_argument("--selected_token_config", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--single_results_path", default=None,
        help="Existing single-feature steering merged JSON. Defaults to "
             "results/<target_model>/steering_screen/<scope>_<label>/"
             "steering_delta_cav_merged_<mode>.json")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    if args.alpha is None and args.ratio is None:
        args.ratio = 25
    if args.merge:
        run_merge(args)
    else:
        run_screen(args)


if __name__ == "__main__":
    main()
