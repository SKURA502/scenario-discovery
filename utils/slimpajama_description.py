"""Generate SAE feature descriptions from a domain-balanced SlimPajama sample."""

from collections import Counter
import glob
import heapq
import json
import os
from typing import Dict, Iterable, List, Tuple

import torch


SLIMPAJAMA_ROOT = os.getenv("SLIMPAJAMA_DISK_PATH", "")
SLIMPAJAMA_SPLITS = ("train", "validation", "test")
DOMAIN_QUOTAS = {
    "RedPajamaCommonCrawl": 60_000,
    "RedPajamaC4": 40_000,
    "RedPajamaGithub": 20_000,
    "RedPajamaBook": 1_782,
    "RedPajamaArXiv": 14_109,
    "RedPajamaWikipedia": 20_000,
    "RedPajamaStackExchange": 20_000,
}
DEFAULT_SAMPLES = sum(DOMAIN_QUOTAS.values())
DOMAIN_NAMES = {
    "RedPajamaCommonCrawl": "CommonCrawl",
    "RedPajamaC4": "C4",
    "RedPajamaGithub": "GitHub",
    "RedPajamaBook": "Books",
    "RedPajamaArXiv": "ArXiv",
    "RedPajamaWikipedia": "Wikipedia",
    "RedPajamaStackExchange": "StackExchange",
}


def _domain_quotas(total_samples: int) -> Dict[str, int]:
    if total_samples != DEFAULT_SAMPLES:
        raise ValueError(
            f"total_samples must be {DEFAULT_SAMPLES} for the configured fixed domain quotas"
        )
    return dict(DOMAIN_QUOTAS)


def iter_balanced_slimpajama(
    total_samples: int,
    dataset_root: str = SLIMPAJAMA_ROOT,
) -> Iterable[Tuple[int, str, str]]:
    """Yield the first documents per domain until the exact quotas are met."""
    import pyarrow.ipc as ipc

    quotas = _domain_quotas(total_samples)
    counts = Counter()
    row_idx = 0
    shard_paths = [
        shard_path
        for split in SLIMPAJAMA_SPLITS
        for shard_path in sorted(glob.glob(os.path.join(dataset_root, split, "*.arrow")))
    ]
    if not shard_paths:
        raise FileNotFoundError(f"No SlimPajama Arrow shards found under {dataset_root}")

    for shard_path in shard_paths:
        with open(shard_path, "rb") as f:
            for batch in ipc.open_stream(f):
                texts = batch.column(batch.schema.get_field_index("text"))
                metas = batch.column(batch.schema.get_field_index("meta")).to_pylist()
                for local_idx, meta in enumerate(metas):
                    domain = (meta or {}).get("redpajama_set_name", "")
                    if domain in quotas and counts[domain] < quotas[domain]:
                        text = texts[local_idx].as_py()
                        yield row_idx, domain, text
                        counts[domain] += 1
                        if all(counts[d] == quota for d, quota in quotas.items()):
                            return
                    row_idx += 1

    missing = {d: quotas[d] - counts[d] for d in quotas if counts[d] < quotas[d]}
    raise ValueError(
        f"SlimPajama does not contain enough unique documents for total_samples={total_samples}. "
        f"Missing quotas: {missing}"
    )


class _StopForward(Exception):
    """从目标层的 forward hook 中抛出，用于提前终止前向传播。

    我们只需要 sae_base.layer 这一层的隐藏状态，但 AutoModelForCausalLM.forward
    会继续跑完剩余的 transformer 层并计算整个词表上的 LM head logits——这部分
    对于一个 8B/百K 词表的模型来说，开销不亚于再多跑好几层 transformer，且完全
    没有用到。在目标层的 hook 里拿到隐藏状态后立刻抛出该异常，被外层 except 捕获，
    就能跳过剩余层和 LM head 投影。
    """


def _selected_feature_activations(hidden, sae_base, feature_ids: List[int]) -> torch.Tensor:
    hidden = hidden.to(dtype=sae_base.dtype, device=sae_base.device)
    hidden = hidden / sae_base.norm_factor * (sae_base.act_dim ** 0.5)
    feature_tensor = torch.tensor(feature_ids, dtype=torch.long, device=sae_base.device)
    weights = sae_base.sae["W_enc"].index_select(1, feature_tensor)
    latent = torch.einsum("bld,df->blf", hidden, weights)
    if sae_base.sae["b_enc"] is not None:
        latent = latent + sae_base.sae["b_enc"].index_select(0, feature_tensor)
    return torch.relu(latent).float()


def _annotate_text(tokenizer, token_ids: List[int], acts: List[float], highlight_k: int) -> str:
    if not token_ids:
        return ""
    highlight_n = min(highlight_k, len(token_ids))
    top_positions = set(
        sorted(range(len(acts)), key=lambda i: acts[i], reverse=True)[:highlight_n]
    )
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    for i in top_positions:
        tokens[i] = f"[{tokens[i]}]"
    return tokenizer.convert_tokens_to_string(tokens)


def _decoder_data(model_base, sae_base, feature_idx: int) -> dict:
    import torch.nn.functional as F

    decoder_vec = sae_base.sae["W_dec"][feature_idx : feature_idx + 1]
    norm = model_base._get_model_norm_modules()
    lm_head = model_base._get_model_lm_head().weight
    with torch.no_grad():
        logits = norm(decoder_vec).float() @ lm_head.float().T
        probs = F.softmax(logits[0], dim=-1)
        entropy = -(probs * torch.log(probs + 1e-12)).sum().item()
        top_probs, top_ids = torch.topk(probs, k=25)
    return {
        "decoder_entropy": entropy,
        "top25_decoder_tokens": [
            {
                "token": model_base.tokenizer.convert_ids_to_tokens(int(token_id)),
                "prob": float(prob),
            }
            for token_id, prob in zip(top_ids.tolist(), top_probs.tolist())
        ],
    }


def describe_balanced_slimpajama_features(
    model_base,
    sae_base,
    feature_ids: List[int],
    output_root: str,
    total_samples: int = DEFAULT_SAMPLES,
    top_texts: int = 20,
    seq_len: int = 512,
    batch_size: int = 4,
    dataset_root: str = SLIMPAJAMA_ROOT,
) -> Dict[int, str]:
    """为每个 feature 产出两个榜单：

    topk_text.jsonl  —— 按整段平均激活（avg_activation）排序，[] 高亮 top-20 token；
    topk_token.jsonl —— 按单 token 峰值激活（max_token_activation）排序，[] 只高亮 1 个峰值 token。
    """
    feature_ids = sorted(set(int(x) for x in feature_ids))
    tokenizer = model_base.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # special token（如 llama 的 <|begin_of_text|>/<|start_header_id|>/<|eot_id|>、
    # qwen 的 <|endoftext|>/<|im_start|>、ministral 的 <s>/</s>/[INST]/<SPECIAL_N> 等）
    # 的隐藏状态向量模长通常远大于普通 token，导致它们的激活值经常霸占
    # max_token_activation 排名、被误标为"该 feature 的触发点"。
    # 注意 tokenizer.all_special_ids 并不完整：例如 llama 的 added_tokens_decoder 中
    # 有 256 个 token 标记为 special=True（含 <|start_header_id|>/<|end_header_id|>/
    # <|eom_id|> 等结构 token），但 all_special_ids 只返回其中 2 个（bos/eos）。
    # 因此改为直接遍历 added_tokens_decoder 取 special=True 的 id 集合，三个模型上
    # 验证过它都是 all_special_ids 的超集，覆盖更完整，且仍是通用写法。
    special_ids = {
        int(tid) for tid, tok in tokenizer.added_tokens_decoder.items() if tok.special
    }

    text_heaps = {feature_idx: [] for feature_idx in feature_ids}
    token_heaps = {feature_idx: [] for feature_idx in feature_ids}
    sample_counts = Counter()
    serial = 0

    def process_batch(records: List[Tuple[int, str, str]]) -> None:
        nonlocal serial
        texts = [record[2] for record in records]
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=seq_len,
            add_special_tokens=True,
        )
        input_ids = encoded["input_ids"].to(model_base.model.device)
        attention_mask = encoded["attention_mask"].to(model_base.model.device)
        hidden_cache = [None]

        def hook_fn(_module, _inputs, output):
            hidden_cache[0] = (output[0] if isinstance(output, tuple) else output).detach()
            raise _StopForward()

        hook = model_base.model_block_modules[sae_base.layer].register_forward_hook(hook_fn)
        try:
            with torch.no_grad():
                model_base.model(input_ids=input_ids, attention_mask=attention_mask)
        except _StopForward:
            pass
        finally:
            hook.remove()

        acts = _selected_feature_activations(hidden_cache[0], sae_base, feature_ids).cpu()
        ids_cpu = input_ids.cpu()
        masks_cpu = attention_mask.bool().cpu()

        for batch_idx, (dataset_idx, raw_domain, _text) in enumerate(records):
            valid = masks_cpu[batch_idx]
            token_ids = ids_cpu[batch_idx][valid].tolist()
            row_acts = acts[batch_idx][valid]
            sample_counts[raw_domain] += 1

            is_special = torch.tensor(
                [tid in special_ids for tid in token_ids], dtype=torch.bool
            )
            non_special = ~is_special

            for feature_col, feature_idx in enumerate(feature_ids):
                feature_acts = row_acts[:, feature_col]
                scored_acts = feature_acts[non_special] if non_special.any() else feature_acts
                max_activation = float(scored_acts.max().item())
                avg_activation = float(scored_acts.mean().item())

                # 排名/标注时把 special token 位置压到 -inf，避免它们被选为
                # max_token_activation 或被 [] 高亮，但文本展示仍保留这些 token 以保持上下文完整。
                ranking_acts = feature_acts.clone()
                ranking_acts[is_special] = float("-inf")

                # 注意：这里先只存轻量数据（token_ids + ranking_acts），不立刻调用
                # _annotate_text。每个样本都要对每个 feature 跑一遍 _annotate_text 的话
                # （纯 Python 的 token 排序 + convert_ids_to_tokens + convert_tokens_to_string），
                # 总样本量是十几万级别，绝大多数结果会被 heap 直接丢弃，纯属浪费。
                # 真正需要标注文本的只有最终进入 top_texts 的极少数记录，所以把
                # _annotate_text 推迟到最后写文件时只对 top-K 调用一次。
                record = {
                    "max_token_activation": max_activation,
                    "avg_activation": avg_activation,
                    "dataset_row_index": dataset_idx,
                    "domain": DOMAIN_NAMES[raw_domain],
                    "token_ids": token_ids,
                    "ranking_acts": ranking_acts,
                }
                serial += 1
                # 同一条 record 同时进入两个 heap：一个按整段平均激活排序
                # （topk_text），一个按单 token 峰值排序（topk_token）。
                for heap, key in (
                    (text_heaps[feature_idx], avg_activation),
                    (token_heaps[feature_idx], max_activation),
                ):
                    item = (key, serial, record)
                    if len(heap) < top_texts:
                        heapq.heappush(heap, item)
                    elif item[:2] > heap[0][:2]:
                        heapq.heapreplace(heap, item)

    batch = []
    processed = 0
    for dataset_idx, domain, text in iter_balanced_slimpajama(total_samples, dataset_root):
        batch.append((dataset_idx, domain, text))
        if len(batch) == batch_size:
            process_batch(batch)
            processed += len(batch)
            if processed % 100 == 0 or processed == total_samples:
                print(f"[balanced-description] processed {processed}/{total_samples}", flush=True)
            batch = []
    if batch:
        process_batch(batch)
        processed += len(batch)
        print(f"[balanced-description] processed {processed}/{total_samples}", flush=True)

    base_metadata = {
        "total_samples": total_samples,
        "domain_counts": {DOMAIN_NAMES[k]: sample_counts[k] for k in DOMAIN_QUOTAS},
        "seq_len": seq_len,
        "top_texts": top_texts,
        "dataset_root": dataset_root,
        "dataset_splits": list(SLIMPAJAMA_SPLITS),
    }

    def _render_entry(row: dict, primary_key: str, highlight_k: int) -> dict:
        # 非破坏性渲染：同一条 record 可能同时出现在 topk_text 和 topk_token
        # 两个榜单里，所以不能 pop 掉 token_ids/ranking_acts，否则另一个文件
        # 渲染时会拿不到数据。每个文件按各自的 highlight_k 现算文本。
        text = _annotate_text(
            tokenizer, row["token_ids"], row["ranking_acts"].tolist(), highlight_k=highlight_k
        )
        secondary_key = (
            "avg_activation" if primary_key == "max_token_activation" else "max_token_activation"
        )
        return {
            primary_key: row[primary_key],
            secondary_key: row[secondary_key],
            "dataset_row_index": row["dataset_row_index"],
            "domain": row["domain"],
            "text": text,
        }

    result = {}
    for feature_idx in feature_ids:
        feature_dir = os.path.join(output_root, f"feature_{feature_idx}")
        os.makedirs(feature_dir, exist_ok=True)
        # 只有此刻才把 token_ids/ranking_acts 渲染成带 [] 高亮的文本，
        # 整个扫描过程中渲染只会执行 len(feature_ids) * top_texts * 2 次。
        text_ranked = [item[2] for item in sorted(text_heaps[feature_idx], reverse=True)]
        token_ranked = [item[2] for item in sorted(token_heaps[feature_idx], reverse=True)]

        # topk_text.jsonl：按整段平均激活降序，[] 高亮 top-20 token。
        with open(os.path.join(feature_dir, "topk_text.jsonl"), "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {"feature_idx": feature_idx, "ranking": "avg_activation", **base_metadata},
                    ensure_ascii=False,
                )
                + "\n"
            )
            for row in text_ranked:
                f.write(
                    json.dumps(_render_entry(row, "avg_activation", highlight_k=20), ensure_ascii=False)
                    + "\n"
                )

        # topk_token.jsonl：按单 token 峰值降序，[] 只高亮 1 个峰值 token。
        with open(os.path.join(feature_dir, "topk_token.jsonl"), "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {"feature_idx": feature_idx, "ranking": "max_token_activation", **base_metadata},
                    ensure_ascii=False,
                )
                + "\n"
            )
            for row in token_ranked:
                f.write(
                    json.dumps(
                        _render_entry(row, "max_token_activation", highlight_k=1), ensure_ascii=False
                    )
                    + "\n"
                )

        with open(os.path.join(feature_dir, "decoder_entropy.json"), "w", encoding="utf-8") as f:
            json.dump(_decoder_data(model_base, sae_base, feature_idx), f, ensure_ascii=False, indent=2)
        result[feature_idx] = feature_dir
    return result
