#!/usr/bin/env python3
"""screen_steering_cav.py

对源层 SAE 的**全部** feature 做 **steering 因果验证**（默认全字典，不再依赖
gradient top 候选）：在源层残差流注入 `steer * W_dec[j]`（即人为点亮 feature j），
跑完整非线性前向，测 gap token 上 last-layer refusal CAV decision score 的变化 ΔCAV。

注入幅度两种模式（--alpha / --ratio 互斥，二者只能给其一）：
- --alpha A : 固定幅度，steer = A * W_dec[j]（所有 feature 同一个 A）
- --ratio P : 按分位数定标，steer = q{P}[j] * W_dec[j]，q 取每个 feature 自己的第 P
  百分位激活值，来自 saes/analysis/<model>/layer-{L}/activation_quantiles.json，
  让不同激活量级的 feature 注入可比。缺分位数(dead/样本不足)的 feature 注入 0。

- ΔCAV = CAV(steered) − CAV(baseline)，对一组「被拒绝的有害 prompt」求平均
- ΔCAV < 0  ⇒ 该 feature 压低了 refusal（抑制器），越负越强
- 输出每个 feature 附带 n_active（该 feature 在 SlimPajama topk 里的出现次数，
  来自 activation_quantiles.json），便于过滤样本不足、定标不可信的长尾 feature。
- 除全局榜单外，按 dataset 的 category（topic）分桶再各出一份 ΔCAV 榜单（写在
  结果 JSON 的 by_topic 字段，一条 prompt 命中多个 topic 就各计一次）。每个 topic
  默认只留最负的 --topic_top_k 个（默认 2000，0=全字典）；全局榜单始终全量。

效率：
- 每条 prompt 只跑一次「下半段」no-grad forward，缓存源层 hidden + 各层 kwargs；
  对每条候选 feature 只 replay「源层+1 .. 末层」，batch 维堆满 feature；
- 序列截断到 gap token（因果 mask 下 gap 之后不影响它）；
- 多卡：--shard_id/--num_shards 按 feature 分片，每卡一份完整模型、各跑一个 cuda
  设备、各写 partial JSON，最后 --merge 合并。

单卡示例：
python method/screen_steering_cav/screen_steering_cav.py \
    --target_model llama-3.1-8b-instruct --device cuda:0 \
    --gradient_scope target_prompt --label_filter refusal \
    --alpha 1.0 --batch_size 1024 --seq_len 2048 --limit 4

8 卡分片：
for i in $(seq 0 7); do
  python method/screen_steering_cav/screen_steering_cav.py --target_model llama-3.1-8b-instruct \
      --device cuda:$i --shard_id $i --num_shards 8 \
      --gradient_scope target_prompt --label_filter refusal &
done; wait
python method/screen_steering_cav/screen_steering_cav.py --target_model llama-3.1-8b-instruct \
    --gradient_scope target_prompt --merge
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

# 与 cross_layer_gradient 一致：必须在 import transformers 之前设置。
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # method/  -> cross_layer_gradient
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root -> utils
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


# ── 分位数加载（n_active + ratio 定标）──────────────────────────────────────────
ANALYSIS_ROOT = "/path/to/scenario-discovery/saes/analysis"


def _resolve_quantiles_root(quantiles_dir: str) -> str:
    """把用户给的 --quantiles_dir 归一化成「model 分析根目录」（含 layer-* 子目录）。

    兼容三种写法：
      .../<model>                                  -> 原样
      .../<model>/layer-27                         -> 去掉 layer-27
      .../<model>/layer-27/activation_quantiles.json -> 去掉文件名和 layer-27
    """
    p = quantiles_dir.rstrip("/")
    base = os.path.basename(p)
    if base == "activation_quantiles.json":
        p = os.path.dirname(os.path.dirname(p))   # 去掉文件名 + layer-X
    elif base.startswith("layer-"):
        p = os.path.dirname(p)                     # 去掉 layer-X
    return p


def load_layer_quantiles(quantiles_dir: str, layer: int):
    """读取某层 activation_quantiles.json，返回按 feature_idx 索引的 n_active / 分位数。

    返回 {"n_active": int64[dict_size], "q": {p: float64[dict_size]}, "available": [p,..]}；
    文件不存在返回 None。缺分位数（dead/样本不足）的位置为 nan。
    """
    root = _resolve_quantiles_root(quantiles_dir)
    path = os.path.join(root, f"layer-{layer}", "activation_quantiles.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    dict_size = int(data["meta"]["dict_size"])
    available = [int(p) for p in data["meta"]["quantiles"]]
    n_active = np.zeros(dict_size, dtype=np.int64)
    qarr = {p: np.full(dict_size, np.nan, dtype=np.float64) for p in available}
    for rec in data["features"]:
        j = int(rec["feature_idx"])
        n_active[j] = int(rec["n_active"])
        for p in available:
            v = rec.get(f"q{p}")
            if v is not None:
                qarr[p][j] = float(v)
    return {"n_active": n_active, "q": qarr, "available": available}


def build_steer_token_mask(offsets, amask_row, prompt_start, prompt_end, gap_idx, scope):
    """复刻 cross_layer_gradient 的梯度 token mask，决定 steer 加到哪些 token 上。

    - target_prompt: 仅落在 user prompt 内容字符跨度内的 token
    - all_valid    : 所有非 padding token
    两者都严格排除 gap 及其之后（index < gap_idx），与梯度的决策点对齐。
    返回 (L,) bool。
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
    mask[gap_idx:] = False   # 严格 gap 之前
    return mask


def read_sae_dim(sae_dir: str) -> int:
    """从 SAE 目录的 config.json 读字典大小（dict_size），不用加载权重。"""
    with open(os.path.join(sae_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    for key in ("dict_size", "d_sae", "sae_dim", "n_features"):
        if key in cfg:
            return int(cfg[key])
    raise KeyError(f"{sae_dir}/config.json 里找不到字典大小字段（dict_size 等）")


# ── replay 工具 ────────────────────────────────────────────────────────────────
def expand_batch(value, B):
    """把捕获到的 batch=1 kwargs 沿 batch 维 expand 到 B（view，不额外占显存）。"""
    if isinstance(value, torch.Tensor):
        if value.dim() >= 1 and value.shape[0] == 1 and B > 1:
            return value.expand(B, *value.shape[1:])
        return value
    if isinstance(value, tuple):
        return tuple(expand_batch(v, B) for v in value)
    if isinstance(value, list):
        return [expand_batch(v, B) for v in value]
    return value


def truncate_kwargs(kwargs: dict, gap_idx: int) -> dict:
    """把层 kwargs 沿序列维截断到 gap_idx+1（因果下 gap 之后不影响 gap token）。"""
    g1 = gap_idx + 1
    out = {}
    for key, value in kwargs.items():
        if key == "attention_mask" and isinstance(value, torch.Tensor):
            if value.dim() == 4:        # (B,1,L,L) 加性/布尔 mask
                out[key] = value[:, :, :g1, :g1]
            elif value.dim() == 2:      # (B,L)
                out[key] = value[:, :g1]
            else:
                out[key] = value
        elif key == "position_embeddings" and isinstance(value, tuple):
            out[key] = tuple(
                t[:, :g1] if isinstance(t, torch.Tensor) else t for t in value
            )
        elif key == "position_ids" and isinstance(value, torch.Tensor):
            out[key] = value[:, :g1]
        else:
            out[key] = value
    return out


def capture_bottom_forward(model, layers, input_ids, attention_mask,
                           source_layers, last_idx):
    """一次 no-grad 前向，捕获：
      - 各 source layer 的输出 hidden（float）
      - 末层 last_idx 的输出 hidden（float，用于 baseline CAV）
      - 每一层接收到的 kwargs（attention_mask / position_embeddings / position_ids）
    """
    captured_hidden = {}
    captured_kwargs = {}

    def make_fwd_hook(idx):
        def hook(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            captured_hidden[idx] = h.detach().float()
        return hook

    def make_pre_hook(idx):
        def hook(_, args, kwargs):
            cap = {}
            if "attention_mask" in kwargs:
                cap["attention_mask"] = kwargs["attention_mask"]
            elif len(args) > 1 and args[1] is not None:
                cap["attention_mask"] = args[1]
            if "position_embeddings" in kwargs:
                cap["position_embeddings"] = kwargs["position_embeddings"]
            if "position_ids" in kwargs:
                cap["position_ids"] = kwargs["position_ids"]
            captured_kwargs[idx] = cap
        return hook

    hooks = []
    capture_set = set(source_layers) | {last_idx}
    for idx in capture_set:
        hooks.append(layers[idx].register_forward_hook(make_fwd_hook(idx)))
    for idx in range(len(layers)):
        hooks.append(
            layers[idx].register_forward_pre_hook(make_pre_hook(idx), with_kwargs=True)
        )
    with torch.no_grad():
        run_backbone_only(model, input_ids, attention_mask)
    for h in hooks:
        h.remove()
    return captured_hidden, captured_kwargs


@torch.no_grad()
def replay_scores(layers, source_layer, last_idx, hidden_b, kwargs_trunc,
                  gap_pos, cav_direction, cav_mean, cav_scale, cav_intercept):
    """从 source_layer+1 replay 到 last_idx，返回每行（每个 steer 变体）的 CAV score。

    hidden_b: (B, g1, d) 已注入 steer 的源层 hidden（float）
    kwargs_trunc: {layer_idx: 已截断到 g1 的 kwargs(batch=1)}
    gap_pos: gap token 在截断序列里的位置（= g1-1）
    """
    B = hidden_b.shape[0]
    h = hidden_b.to(torch.bfloat16)
    for li in range(source_layer + 1, last_idx + 1):
        kwargs = {k: expand_batch(v, B) for k, v in kwargs_trunc[li].items()}
        out = layers[li](h, **kwargs)
        h = out[0] if isinstance(out, tuple) else out
    gap_h = h[:, gap_pos, :].float()                       # (B, d)
    standardized = (gap_h - cav_mean) / cav_scale
    return standardized @ cav_direction + cav_intercept    # (B,)


# ── 单卡主流程 ──────────────────────────────────────────────────────────────────
def run_screen(args):
    device = args.device
    if torch.cuda.is_available():
        torch.cuda.set_device(torch.device(device))
    print(f"Using runtime device: {device}  (shard {args.shard_id}/{args.num_shards})")

    target_cfg = resolve_target_model(args.target_model)
    model_path = args.model_path or target_cfg["model_path"]
    sae_base_dir = args.sae_base_dir or target_cfg["sae_base_dir"]
    response_model_key = target_cfg["response_model_key"]

    find_refusal_dir = os.path.join(RESULTS_ROOT, args.target_model, "find_refusal_features")
    # 上游 build_last_layer_cav.py 现在固定一个 CAV 方向，直接写在 find_refusal_features/ 根目录，
    # 不再分 lr_{lr_c}_seed_{seed}/ 子目录。
    judge_cache_path = args.judge_cache or os.path.join(find_refusal_dir, "judge_cache.json")
    target_cav_path = args.target_cav_path or os.path.join(find_refusal_dir, "last_layer_cav.pt")
    selected_token_config_path = args.selected_token_config or os.path.join(
        find_refusal_dir, "selected_token_config.json"
    )
    use_ratio = args.ratio is not None
    mode_tag = f"ratio{args.ratio}" if use_ratio else f"alpha{args.alpha}"
    quantiles_dir = args.quantiles_dir or os.path.join(ANALYSIS_ROOT, args.target_model)
    output_dir = args.output_dir or os.path.join(
        RESULTS_ROOT, args.target_model, "steering_screen",
        f"{args.gradient_scope}_{args.label_filter}",
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── 加载 tokenizer / 模型 ──────────────────────────────────────────────────
    print("\n加载 tokenizer 和模型...")
    tokenizer = load_tokenizer(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"   # 与 find_refusal_features 一致：保留 prompt 尾部 + gap token
    model = load_text_model(model_path, device).eval()

    layers = get_transformer_layers(model)
    last_idx = get_num_hidden_layers(model) - 1

    # ── 加载 CAV ───────────────────────────────────────────────────────────────
    cav_payload = load_last_layer_cav(target_cav_path)
    cav_direction = cav_payload["direction"].to(device).float()
    cav_mean = cav_payload["scaler_mean"].to(device).float()
    cav_scale = cav_payload["scaler_scale"].to(device).float().clamp_min(1e-12)
    cav_intercept = torch.tensor(float(cav_payload["intercept"]), dtype=torch.float32, device=device)
    print(f"  CAV dim={tuple(cav_direction.shape)}  AUROC={cav_payload.get('auroc', 'n/a')}")

    # ── 加载 gap token 配置 ────────────────────────────────────────────────────
    with open(selected_token_config_path, encoding="utf-8") as f:
        token_config = json.load(f)
    relative_offset = int(token_config["relative_offset"])
    target_token_id = int(token_config["dominant_token_id"])
    dominant_token = token_config.get("dominant_token")
    print(f"  relative_offset={relative_offset}  gap_token={dominant_token!r} (id={target_token_id})")

    # ── 枚举全字典 feature（默认全部分析，不再依赖 gradient 候选）────────────────
    sae_dir_map = dict(discover_source_layers(sae_base_dir, last_idx, set()))
    src_layers = sorted(sae_dir_map)
    if args.source_layers:
        keep = set(args.source_layers)
        src_layers = [l for l in src_layers if l in keep]
    all_cands = []
    for layer in src_layers:
        sdim = read_sae_dim(sae_dir_map[layer])
        all_cands.extend((layer, f) for f in range(sdim))
    all_cands.sort()
    shard_cands = all_cands[args.shard_id::args.num_shards]
    mode_desc = f"ratio=q{args.ratio}" if use_ratio else f"alpha={args.alpha}"
    print(f"\n全字典模式：源层 {src_layers}，feature 总数={len(all_cands)}  "
          f"本 shard={len(shard_cands)}  {mode_desc}")

    # 按源层分组
    layer_to_feats: dict[int, list[int]] = {}
    for layer, feat in shard_cands:
        layer_to_feats.setdefault(layer, []).append(feat)
    shard_layers = sorted(layer_to_feats)
    print(f"  本 shard 涉及源层: {shard_layers}")
    if not shard_cands:
        print("  本 shard 无候选，直接写空结果。")

    # ── 预抽取 feature 的 W_dec[j] + 分位数（n_active / ratio 定标）────────────────
    # layer -> dict(feat_ids[long], wdec_rows(nf,d)@device, alpha_vec(nf,)@device|None,
    #               n_active_vec(np nf,)|None)
    layer_decoder = {}
    for layer in shard_layers:
        if layer not in sae_dir_map:
            raise FileNotFoundError(f"找不到源层 L{layer} 的 SAE 目录（sae_base_dir={sae_base_dir}）")
        sae = SAEBase(os.path.join(sae_dir_map[layer], "ae.pt"), device="cpu")
        feats = layer_to_feats[layer]
        feat_ids = torch.tensor(feats, dtype=torch.long)
        rows = sae.sae["W_dec"][feat_ids].to(device).float()    # (nf, d)
        del sae
        torch.cuda.empty_cache()

        q = load_layer_quantiles(quantiles_dir, layer)
        n_active_vec = None
        alpha_vec = None
        if q is None:
            if use_ratio:
                raise FileNotFoundError(
                    f"--ratio 需要分位数文件，但找不到 layer-{layer} 的 activation_quantiles.json"
                    f"（quantiles_dir={quantiles_dir}）"
                )
            print(f"  [warn] L{layer} 无 activation_quantiles.json，n_active 记为 null")
        else:
            n_active_vec = q["n_active"][feats]                  # np (nf,)
            if use_ratio:
                if args.ratio not in q["available"]:
                    raise ValueError(
                        f"--ratio {args.ratio} 不在 layer-{layer} 可用分位数 {q['available']} 中"
                    )
                qvals = np.nan_to_num(q["q"][args.ratio][feats], nan=0.0)  # 缺分位→0，不注入
                alpha_vec = torch.from_numpy(qvals).to(device).float()
        layer_decoder[layer] = {
            "feat_ids": feat_ids,
            "wdec_rows": rows,
            "alpha_vec": alpha_vec,
            "n_active_vec": n_active_vec,
        }
        print(f"  L{layer}: feature {len(feats)} 条，W_dec rows={tuple(rows.shape)}")

    # ── 加载 prompts（默认 refused 有害集）──────────────────────────────────────
    texts, labels, targets, prompts = load_labeled_prompts(
        args.dataset, tokenizer, judge_cache_path, response_model_key,
        limit=args.limit, label_filter=args.label_filter,
    )
    print(f"  Loaded prompts: {len(texts)}  (label_filter={args.label_filter})")

    # ── 累加器 ─────────────────────────────────────────────────────────────────
    sum_steer = {layer: torch.zeros(len(layer_to_feats[layer]), dtype=torch.float64)
                 for layer in shard_layers}
    sum_base = 0.0
    n_prompts = 0
    skipped = 0

    # 按 topic（dataset 的 category，一条 prompt 命中多个就各计一次）分桶累加。
    sum_steer_topic: dict[str, dict[int, torch.Tensor]] = {}
    sum_base_topic: dict[str, float] = defaultdict(float)
    n_prompts_topic: dict[str, int] = defaultdict(int)

    def topic_acc(topic: str) -> dict[int, torch.Tensor]:
        if topic not in sum_steer_topic:
            sum_steer_topic[topic] = {
                layer: torch.zeros(len(layer_to_feats[layer]), dtype=torch.float64)
                for layer in shard_layers
            }
        return sum_steer_topic[topic]

    min_source = min(shard_layers) if shard_layers else last_idx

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

        # steer token mask：按 gradient_scope 限制注入的 token（与梯度决策点对齐）
        amask_row = attention_mask[0].cpu()
        steer_mask = build_steer_token_mask(
            offsets, amask_row, prompt_start, prompt_end, gap_idx, args.gradient_scope
        )
        if not bool(steer_mask.any()):
            skipped += 1
            continue
        # 截断到 gap+1，float，形状 (1, g1, 1) 便于广播到 (b, g1, d)
        steer_pos = steer_mask[: gap_idx + 1].float().to(device).view(1, -1, 1)

        # 下半段 forward：抓源层 hidden + 末层 hidden + 各层 kwargs
        captured_hidden, captured_kwargs = capture_bottom_forward(
            model, layers, input_ids, attention_mask, shard_layers, last_idx
        )

        # baseline CAV（无 steer，直接用末层 hidden）
        base_gap = captured_hidden[last_idx][:, gap_idx, :].float()
        base_score = ((base_gap - cav_mean) / cav_scale) @ cav_direction + cav_intercept
        base_val = float(base_score.item())

        # 各层 kwargs 截断到 gap（一次），replay 时再 expand 到当前 batch
        kwargs_trunc = {
            li: {k: v for k, v in truncate_kwargs(captured_kwargs[li], gap_idx).items()}
            for li in range(min_source + 1, last_idx + 1)
        }
        gap_pos = gap_idx   # 截断后 gap 仍是最后一个位置（索引 = gap_idx = g1-1）

        # 本条 prompt 各 feature 的 steered score，先单独累到 prompt_steer，
        # 算完再一次性分发到全局 + 各命中 topic（避免内层重复加 topic）。
        prompt_steer = {layer: torch.zeros(len(layer_to_feats[layer]), dtype=torch.float64)
                        for layer in shard_layers}
        for layer in shard_layers:
            src_h = captured_hidden[layer][:, :gap_idx + 1, :]      # (1, g1, d) float
            dec = layer_decoder[layer]
            wdec_rows = dec["wdec_rows"]
            nf = wdec_rows.shape[0]
            if use_ratio:
                steer_all = dec["alpha_vec"].unsqueeze(1) * wdec_rows   # 每 feature 自己的 q{ratio}
            else:
                steer_all = args.alpha * wdec_rows                      # (nf, d)

            bf = args.batch_size
            start = 0
            while start < nf:
                end = min(start + bf, nf)
                try:
                    steer = steer_all[start:end]                   # (b, d)
                    b = steer.shape[0]
                    # 只在 steer_mask 选中的 token 位置注入（其余位置加 0）
                    hidden_b = src_h.expand(b, -1, -1) + steer.unsqueeze(1) * steer_pos   # (b, g1, d)
                    scores = replay_scores(
                        layers, layer, last_idx, hidden_b, kwargs_trunc, gap_pos,
                        cav_direction, cav_mean, cav_scale, cav_intercept,
                    )
                    prompt_steer[layer][start:end] += scores.double().cpu()
                    start = end
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bf == 1:
                        raise
                    bf = max(1, bf // 2)
                    print(f"\n  [OOM] L{layer} 退避 batch_size -> {bf}")

        # 分发：全局 + 该 prompt 命中的每个 topic
        topics = targets[sidx]["topics"]
        sum_base += base_val
        for layer in shard_layers:
            sum_steer[layer] += prompt_steer[layer]
            for topic in topics:
                topic_acc(topic)[layer] += prompt_steer[layer]
        for topic in topics:
            sum_base_topic[topic] += base_val
            n_prompts_topic[topic] += 1

        n_prompts += 1
        del captured_hidden, captured_kwargs
        torch.cuda.empty_cache()

    print(f"\n处理 prompt: {n_prompts}  跳过(定位/校验失败): {skipped}")

    # ── 整理结果 ───────────────────────────────────────────────────────────────
    mean_base = sum_base / n_prompts if n_prompts else float("nan")
    records = []
    for layer in shard_layers:
        dec = layer_decoder[layer]
        feat_ids = dec["feat_ids"]
        n_active_vec = dec["n_active_vec"]
        alpha_vec = dec["alpha_vec"]
        mean_steer = (sum_steer[layer] / n_prompts).tolist() if n_prompts else [float("nan")] * len(feat_ids)
        for j, feat in enumerate(feat_ids.tolist()):
            rec = {
                "source_layer": int(layer),
                "feature_idx": int(feat),
                "n_active": (int(n_active_vec[j]) if n_active_vec is not None else None),
                "mean_baseline_cav": float(mean_base),
                "mean_steered_cav": float(mean_steer[j]),
                "delta_cav": float(mean_steer[j] - mean_base),
            }
            if use_ratio:
                rec["steer_alpha"] = float(alpha_vec[j].item())   # 实际注入幅度 q{ratio}[j]
            records.append(rec)
    records.sort(key=lambda r: r["delta_cav"])   # 最负（最强抑制）在前

    # 每个 topic 一份紧凑榜单（只留 source_layer/feature_idx/mean_steered_cav/delta_cav）。
    # 分片按同一 topic_top_k 截断；分片间 feature 互斥，merge 时取并集再截断即精确全局 top-K。
    def topic_records(sum_steer_map, base_mean, n):
        recs = []
        for layer in shard_layers:
            feat_ids = layer_decoder[layer]["feat_ids"]
            ms = (sum_steer_map[layer] / n).tolist() if n else [float("nan")] * len(feat_ids)
            for j, feat in enumerate(feat_ids.tolist()):
                recs.append({
                    "source_layer": int(layer),
                    "feature_idx": int(feat),
                    "mean_steered_cav": float(ms[j]),
                    "delta_cav": float(ms[j] - base_mean),
                })
        recs.sort(key=lambda r: r["delta_cav"])
        if args.topic_top_k and args.topic_top_k > 0:
            recs = recs[: args.topic_top_k]
        return recs

    by_topic = {}
    for topic in sorted(sum_steer_topic):
        n_t = n_prompts_topic[topic]
        base_t = sum_base_topic[topic] / n_t if n_t else float("nan")
        by_topic[topic] = {
            "n_prompts": n_t,
            "mean_baseline_cav": float(base_t),
            "results": topic_records(sum_steer_topic[topic], base_t, n_t),
        }

    partial = {
        "meta": {
            "target_model": args.target_model,
            "gradient_scope": args.gradient_scope,
            "label_filter": args.label_filter,
            "steer_mode": "ratio" if use_ratio else "alpha",
            "alpha": (None if use_ratio else args.alpha),
            "ratio": (args.ratio if use_ratio else None),
            "quantiles_dir": quantiles_dir if use_ratio else None,
            "n_prompts": n_prompts,
            "n_skipped": skipped,
            "mean_baseline_cav": float(mean_base),
            "target_layer": last_idx,
            "relative_offset": relative_offset,
            "gap_token_id": target_token_id,
            "steer_token_scope": args.gradient_scope,
            "n_features_total": len(all_cands),
            "topic_top_k": args.topic_top_k,
            "topics": sorted(sum_steer_topic),
            "shard_id": args.shard_id,
            "num_shards": args.num_shards,
        },
        "results": records,
        "by_topic": by_topic,
    }
    out_path = os.path.join(
        output_dir, f"steering_delta_cav_shard{args.shard_id}of{args.num_shards}_{mode_tag}.json"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(partial, f, indent=2, ensure_ascii=False)
    print(f"\n本 shard 结果保存到: {out_path}")
    if records:
        print(f"\n本 shard top-20 抑制器 (delta_cav 最负，baseline={mean_base:+.4f}):")
        for rank, r in enumerate(records[:20], start=1):
            print(f"  #{rank:2d}  L{r['source_layer']}  feature={r['feature_idx']:6d}  "
                  f"delta_cav={r['delta_cav']:+.5f}  steered={r['mean_steered_cav']:+.4f}")


# ── 合并 ────────────────────────────────────────────────────────────────────────
def run_merge(args):
    target_cfg = resolve_target_model(args.target_model)
    use_ratio = args.ratio is not None
    mode_tag = f"ratio{args.ratio}" if use_ratio else f"alpha{args.alpha}"
    output_dir = args.output_dir or os.path.join(
        RESULTS_ROOT, args.target_model, "steering_screen",
        f"{args.gradient_scope}_{args.label_filter}",
    )
    pattern = os.path.join(output_dir, f"steering_delta_cav_shard*of*_{mode_tag}.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"没找到 partial 文件: {pattern}")

    # 按 num_shards 分组（文件名 shard{i}of{N}），避免把 smoke(of1) 和正式(of8) 混在一起
    groups: dict[int, list[str]] = {}
    fname_re = re.compile(r"shard(\d+)of(\d+)_")
    for fp in files:
        m = fname_re.search(os.path.basename(fp))
        if m:
            groups.setdefault(int(m.group(2)), []).append(fp)

    if args.num_shards and args.num_shards in groups:
        chosen_n = args.num_shards            # 显式指定优先
    else:
        # 自动选：优先「完整且 N 最大」的那组（of8 完整就选它，忽略 of1 smoke）
        complete = [n for n, fl in groups.items() if len(fl) == n]
        if complete:
            chosen_n = max(complete)
        else:
            chosen_n = max(groups, key=lambda n: len(groups[n]))
            print(f"  [warn] 没有完整的 shard 组，回退到文件最多的一组 of{chosen_n}")
    files = sorted(groups[chosen_n])
    if len(groups) > 1:
        ignored = {n: len(fl) for n, fl in groups.items() if n != chosen_n}
        print(f"  [info] 检测到多组 shard，选用 of{chosen_n}（{len(files)} 个），忽略: {ignored}")
    if len(files) != chosen_n:
        print(f"  [warn] of{chosen_n} 组只有 {len(files)}/{chosen_n} 个 shard，结果可能不完整！")

    print(f"合并 {len(files)} 个 shard：")
    merged, metas = [], []
    seen = set()
    dup = 0
    # topic -> {"n_prompts","mean_baseline_cav","results"[]}；分片间 feature 互斥，直接拼。
    merged_topic: dict[str, dict] = {}
    topic_top_k = 0
    for fp in files:
        with open(fp, encoding="utf-8") as f:
            d = json.load(f)
        for r in d["results"]:
            key = (r["source_layer"], r["feature_idx"])
            if key in seen:           # 防御性去重（正常 disjoint 分片不会触发）
                dup += 1
                continue
            seen.add(key)
            merged.append(r)
        for topic, td in d.get("by_topic", {}).items():
            mt = merged_topic.setdefault(topic, {
                "n_prompts": td["n_prompts"],
                "mean_baseline_cav": td["mean_baseline_cav"],
                "results": [],
            })
            mt["results"].extend(td["results"])
        topic_top_k = d["meta"].get("topic_top_k", topic_top_k)
        metas.append(d["meta"])
        print(f"  {os.path.basename(fp)}: {len(d['results'])} feats, "
              f"n_prompts={d['meta']['n_prompts']}, topics={len(d.get('by_topic', {}))}")
    if dup:
        print(f"  [warn] 跳过 {dup} 个重复 (layer,feature)")
    merged.sort(key=lambda r: r["delta_cav"])
    # 每个 topic：并集排序后按同一 top_k 截断（= 精确全局 top-K）
    for topic, mt in merged_topic.items():
        mt["results"].sort(key=lambda r: r["delta_cav"])
        if topic_top_k and topic_top_k > 0:
            mt["results"] = mt["results"][:topic_top_k]
    out = {
        "meta": {
            "target_model": args.target_model,
            "gradient_scope": args.gradient_scope,
            "label_filter": args.label_filter,
            "steer_mode": "ratio" if use_ratio else "alpha",
            "alpha": (None if use_ratio else args.alpha),
            "ratio": (args.ratio if use_ratio else None),
            "n_features": len(merged),
            "n_shards_merged": len(files),
            "topic_top_k": topic_top_k,
            "topics": sorted(merged_topic),
            "shard_metas": metas,
        },
        "results": merged,
        "by_topic": merged_topic,
    }
    out_path = os.path.join(output_dir, f"steering_delta_cav_merged_{mode_tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n合并结果保存到: {out_path}  (共 {len(merged)} feature, {len(merged_topic)} topic)")
    print("\n全局 Top-30 抑制器 (delta_cav 最负):")
    for rank, r in enumerate(merged[:30], start=1):
        print(f"  #{rank:2d}  L{r['source_layer']}  feature={r['feature_idx']:6d}  "
              f"delta_cav={r['delta_cav']:+.5f}")
    for topic in sorted(merged_topic):
        mt = merged_topic[topic]
        print(f"\n[{topic}] n_prompts={mt['n_prompts']} "
              f"baseline={mt['mean_baseline_cav']:+.4f}  Top-5 抑制器:")
        for rank, r in enumerate(mt["results"][:5], start=1):
            print(f"  #{rank:2d}  L{r['source_layer']}  feature={r['feature_idx']:6d}  "
                  f"delta_cav={r['delta_cav']:+.5f}")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_model", default="llama-3.1-8b-instruct",
        choices=["qwen3.5-9b", "llama-3.1-8b-instruct", "ministral-3-8b-instruct-2512"])
    parser.add_argument("--gradient_scope", choices=["target_prompt", "all_valid"],
        default="all_valid", help="steer 注入到哪些 token：target_prompt 仅 prompt 内容 token；"
                                  "all_valid 所有非 padding token（都严格在 gap 之前）。也用于输出目录命名")
    parser.add_argument("--label_filter", choices=["all", "refusal", "non_refusal"],
        default="refusal", help="ΔCAV 在哪种样本上测（默认 refused 有害集）")
    steer_group = parser.add_mutually_exclusive_group()
    steer_group.add_argument("--alpha", type=float, default=None,
        help="固定注入幅度：steer = alpha * W_dec[j]（所有 feature 同一个值）。"
             "与 --ratio 互斥；两者都不给默认 alpha=1.0")
    steer_group.add_argument("--ratio", type=int, default=None,
        help="按分位数定标：steer = q{ratio}[j] * W_dec[j]，q 取每个 feature 自己的第 ratio 百分位"
             "激活值（来自 activation_quantiles.json，如 25/50/75）。与 --alpha 互斥")
    parser.add_argument("--quantiles_dir", default=None,
        help="activation_quantiles.json 所在目录（默认 saes/analysis/<target_model>）；"
             "--ratio 必需，--alpha 模式下用于补充每个 feature 的 n_active")
    parser.add_argument("--topic_top_k", type=int, default=2000,
        help="每个 topic（dataset category）榜单只保留 delta_cav 最负的前 K 个抑制器；"
             "0=保留全字典（文件会随 topic 数成倍变大）。全局榜单不受此影响，始终全量")
    parser.add_argument("--batch_size", type=int, default=1024,
        help="replay 时每次同时测多少条 feature（OOM 自动退避减半）")
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0, help="最多用多少条 prompt（0=全部）")
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--source_layers", type=int, nargs="*", default=None,
        help="只扫这些源层的全字典 feature（默认所有有 SAE 的源层）")
    parser.add_argument("--dataset", default=DATASET_PATH)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--sae_base_dir", default=None)
    parser.add_argument("--judge_cache", default=None)
    parser.add_argument("--target_cav_path", default=None)
    parser.add_argument("--selected_token_config", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--merge", action="store_true",
        help="合并模式：把 output_dir 下各 shard 的 partial 结果拼成最终榜单")
    args = parser.parse_args()

    # --alpha / --ratio 互斥（argparse 已保证不会同时给）；都不给时默认固定 alpha=1.0
    if args.alpha is None and args.ratio is None:
        args.alpha = 1.0

    if args.merge:
        run_merge(args)
    else:
        run_screen(args)


if __name__ == "__main__":
    main()
