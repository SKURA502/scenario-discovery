#!/usr/bin/env python3
"""build_feature_activation_quantiles.py

为每个 SAE feature 统计它在 SlimPajama 上的「真实点亮强度」分布，用于给
screen_steering_cav.py 的 steering 注入做 per-feature alpha 定标。

背景
----
不同 feature 的激活量级差异很大（有的峰值 ~37，有的只到 ~3），用一个统一的
alpha = const 去 `steer = alpha * W_dec[j]` 并不可比。本脚本算出每个 feature
激活的 25/50/75 分位数（以及它进 top-k 的次数 n_active 和 max），下游可据此把
alpha 设成「该 feature 第 50/75 分位的激活水平」，让注入幅度跨 feature 可比。

激活口径（与 cross_layer_gradient / screen_steering_cav 完全一致）
----------------------------------------------------------------
  latent = relu(hidden @ W_enc + b_enc)         # 原始 hidden，无 norm_factor、无 normalize_acts
  topk_vals, topk_idx = topk(latent, k=target_l0)
steering 的 `alpha * W_dec[j]` 正好占 latent[j] 的位置，所以分位数就在上面这个
latent（jailbreak utils.sae.SAEBase.encode 的默认行为，normalize_acts=False）上取。
**不要**用 slimpajama_description._selected_feature_activations（它除了 norm_factor、
乘了 sqrt(act_dim)，单位不同）。

统计总体
--------
- 只统计 topk-gated 且 **激活为正** 的条目（topk 凑数的 0 不算）。
- 排除 special token 和 padding 位置（special token 的 hidden 模长异常大，会抬高激活）。
- 语料：utils.slimpajama_description.iter_balanced_slimpajama 的 175,891 篇 domain-balanced
  文档，seq_len=512、add_special_tokens=True，与 description 同口径。

两遍直方图（pass1 求 max，pass2 分箱）+ 多卡分片
------------------------------------------------
pass2 的 per-feature 线性分箱依赖 pass1 的全局 max，所以两阶段之间有 merge 屏障：
  stage=max     : 各 shard 前向求 per-feature max（topk 正值），写 partial
  stage=merge_max: 8 个 partial 取 elementwise max → 全局 max
  stage=hist    : 各 shard 用全局 max 按 [0,max_j] 线性分箱 (B=1024) 累加计数，写 partial
  stage=merge_hist: 计数相加 → 累计计数插值出 25/50/75% → 写最终 JSON
两遍都重新跑模型前向（不缓存中间 topk 到磁盘）。分片按 SlimPajama 文档轮转
（yielded_doc_index % num_shards == shard_id），保持各卡 domain 配比一致。

一键脚本见 method/quantiles/run_build_feature_activation_quantiles.sh。
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

# 与 cross_layer_gradient / screen 一致：必须在 import transformers 之前设置。
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # method/  -> cross_layer_gradient
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root -> utils

from cross_layer_gradient import (
    TARGET_MODELS,
    resolve_target_model,
    load_tokenizer,
    load_text_model,
    get_transformer_layers,
    get_num_hidden_layers,
    run_backbone_only,
)
from utils.sae.sae_base import SAEBase
from utils.slimpajama_description import (
    DEFAULT_SAMPLES,
    SLIMPAJAMA_ROOT,
    iter_balanced_slimpajama,
)

ANALYSIS_ROOT = "/path/to/scenario-discovery/saes/analysis"
DEFAULT_TARGET_MODEL = "llama-3.1-8b-instruct"
DEFAULT_QUANTILES = (0.25, 0.50, 0.75)
DEFAULT_BINS = 1024
DEFAULT_SEQ_LEN = 512


# ── SAE 层发现（不按 target_layer 过滤，27/31 都要）──────────────────────────────
def discover_sae_layers(sae_base_dir: str) -> list[tuple[int, str]]:
    """返回 [(layer_idx, sae_dir), ...]，按层号排序；只要 config.json + ae.pt 都在。"""
    base = Path(sae_base_dir)
    found = []
    for d in sorted(base.iterdir()):
        if not d.is_dir() or not d.name.startswith("layer-"):
            continue
        cfg_path = d / "config.json"
        ae_path = d / "ae.pt"
        if not cfg_path.exists() or not ae_path.exists():
            continue
        with open(cfg_path) as f:
            cfg = json.load(f)
        layer_idx = cfg.get("layer")
        if layer_idx is None:
            continue
        found.append((int(layer_idx), str(d)))
    if not found:
        raise FileNotFoundError(f"在 {sae_base_dir} 下没找到任何含 ae.pt 的 layer-* SAE 目录")
    return found


def load_sae_for_layer(sae_dir: str, device: str) -> tuple[SAEBase, int, int]:
    """加载一层 SAE；top_k 取 config 的 target_l0（不能用 SAEBase 默认 sae_dim//100）。"""
    with open(os.path.join(sae_dir, "config.json")) as f:
        cfg = json.load(f)
    top_k = int(cfg["target_l0"])
    sae = SAEBase(
        os.path.join(sae_dir, "ae.pt"),
        device=device,
        dtype="bfloat16",
        top_k=top_k,
        normalize_acts=False,   # 原始 hidden 上 encode，单位与 steering/gradient 一致
    )
    return sae, top_k, int(sae.sae_dim)


# ── 模型 + 多层 SAE 一次前向 ─────────────────────────────────────────────────────
def build_special_ids(tokenizer) -> set[int]:
    """added_tokens_decoder 里 special=True 的 id（比 all_special_ids 覆盖更全）。"""
    return {int(tid) for tid, tok in tokenizer.added_tokens_decoder.items() if tok.special}


def iter_shard_batches(args, tokenizer):
    """按 doc 轮转分片，产出 (input_ids, attention_mask, keep_mask) batch（已在 device 上）。

    keep_mask: (B, L) bool，True = 非 special 且非 padding 的有效 token。
    """
    device = args.device
    special_ids = build_special_ids(tokenizer)
    special_tensor = torch.tensor(sorted(special_ids), device=device) if special_ids else None

    batch_texts: list[str] = []
    n_yielded = 0
    n_docs_seen = 0

    def flush():
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.seq_len,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        keep = attention_mask.bool()
        if special_tensor is not None:
            is_special = (input_ids.unsqueeze(-1) == special_tensor).any(dim=-1)
            keep = keep & ~is_special
        return input_ids, attention_mask, keep

    for k, (_dataset_idx, _domain, text) in enumerate(
        iter_balanced_slimpajama(args.total_samples, args.dataset_root)
    ):
        if args.limit and n_docs_seen >= args.limit:
            break
        n_docs_seen += 1
        if k % args.num_shards != args.shard_id:
            continue
        batch_texts.append(text)
        n_yielded += 1
        if len(batch_texts) == args.batch_size:
            yield flush()
            batch_texts = []
    if batch_texts:
        yield flush()
    print(f"  shard {args.shard_id}/{args.num_shards}: 本片处理文档 {n_yielded} 篇", flush=True)


@torch.no_grad()
def collect_topk(model, layers, saes, input_ids, attention_mask, keep):
    """一次 backbone 前向，hook 住每个目标层输出，返回 {layer: (vals, feats)}。

    vals/feats 是该 batch 中所有「有效 token × topk」展平后、仅保留正激活的一维张量。
    """
    captured: dict[int, torch.Tensor] = {}

    def make_hook(layer_idx):
        def hook(_module, _inp, out):
            captured[layer_idx] = (out[0] if isinstance(out, tuple) else out).detach()
        return hook

    handles = [layers[L].register_forward_hook(make_hook(L)) for L in saes]
    try:
        run_backbone_only(model, input_ids, attention_mask)
    finally:
        for h in handles:
            h.remove()

    result = {}
    for layer_idx, (sae, _top_k, _dim) in saes.items():
        hidden = captured[layer_idx]
        _latent, topk_vals, topk_idx = sae.encode(hidden)   # (B,L,k)
        kv = topk_vals[keep]        # (Mtok, k) float
        ki = topk_idx[keep]         # (Mtok, k) long
        vals = kv.reshape(-1).float()
        feats = ki.reshape(-1)
        pos = vals > 0
        result[layer_idx] = (vals[pos], feats[pos])
    return result


# ── stage: max ──────────────────────────────────────────────────────────────────
def run_stage_max(args, model, layers, saes, partial_dir):
    tokenizer = load_tokenizer(resolve_target_model(args.target_model)["model_path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_by_layer = {
        L: torch.zeros(dim, dtype=torch.float32, device=args.device)
        for L, (_sae, _k, dim) in saes.items()
    }
    for input_ids, attention_mask, keep in tqdm(
        iter_shard_batches(args, tokenizer), desc=f"[max] shard{args.shard_id}"
    ):
        topk = collect_topk(model, layers, saes, input_ids, attention_mask, keep)
        for layer_idx, (vals, feats) in topk.items():
            if vals.numel():
                max_by_layer[layer_idx].scatter_reduce_(
                    0, feats, vals, reduce="amax", include_self=True
                )

    out = {L: t.cpu() for L, t in max_by_layer.items()}
    path = os.path.join(partial_dir, f"max_shard{args.shard_id}of{args.num_shards}.pt")
    torch.save(out, path)
    print(f"[max] shard 结果 -> {path}")


def run_stage_merge_max(args, saes, partial_dir):
    pattern = os.path.join(partial_dir, f"max_shard*of{args.num_shards}.pt")
    files = sorted(glob.glob(pattern))
    if len(files) != args.num_shards:
        print(f"  [warn] 期望 {args.num_shards} 个 max partial，实际 {len(files)} 个：{files}")
    if not files:
        raise FileNotFoundError(f"没找到 max partial：{pattern}")

    global_max = None
    for fp in files:
        part = torch.load(fp, map_location="cpu")
        if global_max is None:
            global_max = {L: t.clone() for L, t in part.items()}
        else:
            for L, t in part.items():
                global_max[L] = torch.maximum(global_max[L], t)
    path = os.path.join(partial_dir, "global_max.pt")
    torch.save(global_max, path)
    for L in sorted(global_max):
        gm = global_max[L]
        print(f"[merge_max] layer-{L}: dict={gm.numel()} "
              f"max={gm.max().item():.4f} 非零feature={(gm > 0).sum().item()}")
    print(f"[merge_max] 全局 max -> {path}")


# ── stage: hist ──────────────────────────────────────────────────────────────────
def run_stage_hist(args, model, layers, saes, partial_dir):
    tokenizer = load_tokenizer(resolve_target_model(args.target_model)["model_path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    gm_path = os.path.join(partial_dir, "global_max.pt")
    if not os.path.exists(gm_path):
        raise FileNotFoundError(f"缺少全局 max（请先跑 merge_max）：{gm_path}")
    global_max = {L: t.to(args.device) for L, t in torch.load(gm_path, map_location="cpu").items()}

    B = args.bins
    hist_by_layer = {
        L: torch.zeros(dim * B, dtype=torch.int64, device=args.device)
        for L, (_sae, _k, dim) in saes.items()
    }
    for input_ids, attention_mask, keep in tqdm(
        iter_shard_batches(args, tokenizer), desc=f"[hist] shard{args.shard_id}"
    ):
        topk = collect_topk(model, layers, saes, input_ids, attention_mask, keep)
        for layer_idx, (vals, feats) in topk.items():
            if not vals.numel():
                continue
            mx = global_max[layer_idx][feats]            # (M,) 对应 feature 的全局 max
            safe = mx.clamp_min(1e-12)
            b = torch.floor(vals / safe * B).long().clamp_(0, B - 1)
            flat = feats * B + b
            hist_by_layer[layer_idx].scatter_add_(
                0, flat, torch.ones_like(flat, dtype=torch.int64)
            )

    out = {L: t.cpu().view(-1, B) for L, t in hist_by_layer.items()}
    path = os.path.join(partial_dir, f"hist_shard{args.shard_id}of{args.num_shards}.pt")
    torch.save(out, path)
    print(f"[hist] shard 结果 -> {path}")


def quantiles_from_hist(hist: torch.Tensor, max_vals: torch.Tensor, qs):
    """从 (F,B) 计数直方图按累计计数 + 桶内线性插值求分位数。

    返回 (n_active(F,), {q: values(F,)})；n_active=0 的 feature 分位数为 nan。
    """
    F, B = hist.shape
    counts = hist.double()
    n_active = counts.sum(dim=1)                       # (F,)
    cum = torch.cumsum(counts, dim=1)                  # (F,B)
    binwidth = max_vals.double() / B                   # (F,)
    out = {}
    for q in qs:
        target = q * n_active                          # (F,) 目标 rank
        idx = torch.searchsorted(cum, target.unsqueeze(1), right=False).squeeze(1)
        idx = idx.clamp_(0, B - 1)                     # 落在哪个 bin
        prev_idx = (idx - 1).clamp_min(0)
        cum_before = torch.where(idx > 0, cum.gather(1, prev_idx.unsqueeze(1)).squeeze(1),
                                 torch.zeros_like(target))
        count_in = counts.gather(1, idx.unsqueeze(1)).squeeze(1)
        frac = torch.where(count_in > 0, (target - cum_before) / count_in,
                           torch.zeros_like(target))
        val = (idx.double() + frac) * binwidth
        val = torch.where(n_active > 0, val, torch.full_like(val, float("nan")))
        out[q] = val
    return n_active, out


def run_stage_merge_hist(args, saes, partial_dir):
    gm_path = os.path.join(partial_dir, "global_max.pt")
    global_max = torch.load(gm_path, map_location="cpu")

    pattern = os.path.join(partial_dir, f"hist_shard*of{args.num_shards}.pt")
    files = sorted(glob.glob(pattern))
    if len(files) != args.num_shards:
        print(f"  [warn] 期望 {args.num_shards} 个 hist partial，实际 {len(files)} 个：{files}")
    if not files:
        raise FileNotFoundError(f"没找到 hist partial：{pattern}")

    total = None
    for fp in files:
        part = torch.load(fp, map_location="cpu")
        if total is None:
            total = {L: t.clone() for L, t in part.items()}
        else:
            for L, t in part.items():
                total[L] += t

    qs = list(args.quantiles)
    model_root = os.path.join(ANALYSIS_ROOT, args.target_model)
    for L in sorted(total):
        hist = total[L]
        mx = global_max[L]
        n_active, qvals = quantiles_from_hist(hist, mx, qs)

        n_active_np = n_active.long().numpy()
        mx_np = mx.numpy()
        qnp = {q: qvals[q].numpy() for q in qs}

        features = []
        for j in range(hist.shape[0]):
            rec = {
                "feature_idx": j,
                "n_active": int(n_active_np[j]),
                "max": round(float(mx_np[j]), 6),
            }
            for q in qs:
                v = qnp[q][j]
                rec[f"q{int(round(q * 100))}"] = None if np.isnan(v) else round(float(v), 6)
            features.append(rec)

        layer_dir = os.path.join(model_root, f"layer-{L}")
        os.makedirs(layer_dir, exist_ok=True)
        out_path = os.path.join(layer_dir, "activation_quantiles.json")
        payload = {
            "meta": {
                "target_model": args.target_model,
                "layer": L,
                "top_k": saes[L][1],
                "dict_size": int(hist.shape[0]),
                "n_docs": args.total_samples if not args.limit else args.limit,
                "n_tokens_active_total": int(n_active.sum().item()),
                "seq_len": args.seq_len,
                "bins": args.bins,
                "quantiles": [int(round(q * 100)) for q in qs],
                "special_excluded": True,
                "padding_excluded": True,
                "topk_zero_excluded": True,
                "num_shards": args.num_shards,
                "units": "relu(hidden @ W_enc + b_enc), raw hidden, normalize_acts=False; "
                         "topk-gated positive activations only",
                "dataset_root": args.dataset_root,
            },
            "features": features,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        n_cov = int((n_active > 0).sum().item())
        print(f"[merge_hist] layer-{L}: {hist.shape[0]} feature "
              f"({n_cov} 有正激活) -> {out_path}")


# ── 主程序 ───────────────────────────────────────────────────────────────────────
def needs_model(stage: str) -> bool:
    return stage in ("max", "hist")


def get_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target_model", default=DEFAULT_TARGET_MODEL,
                   choices=list(TARGET_MODELS.keys()),
                   help="目标模型（目前仅在 llama 上验证；qwen/ministral 配置已就位，可直接试）")
    p.add_argument("--stage", required=True,
                   choices=["max", "merge_max", "hist", "merge_hist"],
                   help="两遍直方图的阶段：max→merge_max→hist→merge_hist")
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch_size", type=int, default=16, help="模型前向 batch（文档数）")
    p.add_argument("--seq_len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--bins", type=int, default=DEFAULT_BINS, help="pass2 per-feature 线性分箱数")
    p.add_argument("--total_samples", type=int, default=DEFAULT_SAMPLES,
                   help=f"balanced SlimPajama 文档总数（硬锁 {DEFAULT_SAMPLES}）")
    p.add_argument("--dataset_root", default=SLIMPAJAMA_ROOT)
    p.add_argument("--limit", type=int, default=0,
                   help="只取前 N 篇文档（smoke 用；会破坏 domain 配额，别看数值）")
    p.add_argument("--quantiles", type=float, nargs="+", default=list(DEFAULT_QUANTILES),
                   help="分位数（小数，如 0.25 0.5 0.75）")
    p.add_argument("--sae_base_dir", default=None, help="覆盖默认 SAE 目录")
    p.add_argument("--layers", type=int, nargs="*", default=None,
                   help="只处理这些层（默认所有有 SAE 的层）")
    p.add_argument("--partial_dir", default=None,
                   help="partial / global_max 存放目录（默认 <ANALYSIS_ROOT>/<model>/_quantile_partials）")
    return p.parse_args()


def main():
    args = get_args()
    if args.num_shards <= 0 or not (0 <= args.shard_id < args.num_shards):
        raise SystemExit("--shard_id 必须落在 [0, num_shards)")

    target_cfg = resolve_target_model(args.target_model)
    sae_base_dir = args.sae_base_dir or target_cfg["sae_base_dir"]
    partial_dir = args.partial_dir or os.path.join(
        ANALYSIS_ROOT, args.target_model, "_quantile_partials"
    )
    os.makedirs(partial_dir, exist_ok=True)

    layer_dirs = discover_sae_layers(sae_base_dir)
    if args.layers is not None:
        keep = set(args.layers)
        layer_dirs = [(L, d) for L, d in layer_dirs if L in keep]
        if not layer_dirs:
            raise SystemExit(f"--layers {args.layers} 在 {sae_base_dir} 下都没有对应 SAE")
    print(f"  target_model : {args.target_model}")
    print(f"  sae_base_dir : {sae_base_dir}")
    print(f"  layers       : {[L for L, _ in layer_dirs]}")
    print(f"  stage        : {args.stage}  shard {args.shard_id}/{args.num_shards}")
    print(f"  partial_dir  : {partial_dir}")

    if needs_model(args.stage):
        if torch.cuda.is_available():
            torch.cuda.set_device(torch.device(args.device))
        model = load_text_model(target_cfg["model_path"], args.device).eval()
        layers = get_transformer_layers(model)
        last_idx = get_num_hidden_layers(model) - 1
        saes = {}
        for L, sae_dir in layer_dirs:
            if L > last_idx:
                print(f"  [warn] 跳过 layer-{L}：超出模型层数 {last_idx}")
                continue
            sae, top_k, dim = load_sae_for_layer(sae_dir, args.device)
            saes[L] = (sae, top_k, dim)
            print(f"  loaded SAE layer-{L}: dict={dim} top_k={top_k}")
        if args.stage == "max":
            run_stage_max(args, model, layers, saes, partial_dir)
        else:
            run_stage_hist(args, model, layers, saes, partial_dir)
    else:
        # merge 阶段不需要模型，但 merge_hist 的 meta 需要 top_k：轻量读 config。
        saes = {}
        for L, sae_dir in layer_dirs:
            with open(os.path.join(sae_dir, "config.json")) as f:
                cfg = json.load(f)
            saes[L] = (None, int(cfg["target_l0"]), int(cfg["dict_size"]))
        if args.stage == "merge_max":
            run_stage_merge_max(args, saes, partial_dir)
        else:
            run_stage_merge_hist(args, saes, partial_dir)


if __name__ == "__main__":
    main()
