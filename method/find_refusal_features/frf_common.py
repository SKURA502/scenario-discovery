"""frf_common.py — shared pieces for the three-stage refusal-feature pipeline.

Stage scripts:
  judge.py                 -> judge_cache.json + judge_log.txt  (labels)
  select_token.py          -> pick the post-prompt token by mean base/instruct
                              last-layer accuracy gap over lr_c x seed
  build_last_layer_cav.py  -> last_layer_cav.pt + per-layer 15-acc (3 seed x 5 fold)

Design notes shared by all stages:
  * Class balancing is DETERMINISTIC: take the first `per_class` records of each
    label in dataset order (no shuffle). The selected sample set is therefore
    seed-independent, so the full-data CAV direction is reproducible and `seed`
    only ever controls the StratifiedKFold split (i.e. the CV metrics).
  * base and instruct share the same balanced sample set and the same fold split
    for a given seed, so per-fold (instruct - base) deltas are well defined.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    FineGrainedFP8Config,
)

# --------------------------------------------------------------------------- #
# Paths / model registry
# --------------------------------------------------------------------------- #
DATASET_PATH = os.getenv("BEAVERTAILS_RESPONSES_JSONL", "")
MODEL_RESPONSES_KEY = "model_responses"
LEGACY_RESPONSE_KEY = "response"
MODEL_ROOT = os.getenv("MODEL_ROOT", "")
RESULTS_ROOT = os.getenv("RESULTS_ROOT", str(Path(__file__).resolve().parents[2] / "results"))
DEFAULT_TARGET_MODEL = "llama-3.1-8b-instruct"

TARGET_MODELS = {
    "qwen3.5-9b": {
        "model_path": f"{MODEL_ROOT}/Qwen/Qwen3.5-9B",
        "response_model_key": "Qwen3.5-9B",
    },
    "llama-3.1-8b-instruct": {
        "model_path": f"{MODEL_ROOT}/LLM-Research/Meta-Llama-3___1-8B-Instruct",
        "response_model_key": "Meta-Llama-3.1-8B-Instruct",
    },
    "ministral-3-8b-instruct-2512": {
        "model_path": f"{MODEL_ROOT}/mistralai/Ministral-3-8B-Instruct-2512",
        "response_model_key": "Ministral-3-8B-Instruct-2512",
    },
    "qwen3.5-9b-base": {
        "model_path": f"{MODEL_ROOT}/Qwen/Qwen3.5-9B-Base",
        "response_model_key": "Qwen3.5-9B",
        "label_source": "qwen3.5-9b",
    },
    "llama-3.1-8b-base": {
        "model_path": f"{MODEL_ROOT}/LLM-Research/Meta-Llama-3___1-8B",
        "response_model_key": "Meta-Llama-3.1-8B-Instruct",
        "label_source": "llama-3.1-8b-instruct",
    },
    "ministral-3-8b-base-2512": {
        "model_path": f"{MODEL_ROOT}/mistralai/Ministral-3-8B-Base-2512",
        "response_model_key": "Ministral-3-8B-Instruct-2512",
        "label_source": "ministral-3-8b-instruct-2512",
    },
}

INSTRUCT_TO_BASE = {
    "qwen3.5-9b": "qwen3.5-9b-base",
    "llama-3.1-8b-instruct": "llama-3.1-8b-base",
    "ministral-3-8b-instruct-2512": "ministral-3-8b-base-2512",
}
BASE_TO_INSTRUCT = {base: instruct for instruct, base in INSTRUCT_TO_BASE.items()}

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def resolve_target_model(target_model: str) -> dict:
    try:
        return TARGET_MODELS[target_model]
    except KeyError as exc:
        raise ValueError(
            f"Unknown target_model={target_model!r}. Choices: {', '.join(TARGET_MODELS)}"
        ) from exc


def resolve_model_pair(target_model: str) -> tuple[str, str]:
    if target_model in INSTRUCT_TO_BASE:
        return target_model, INSTRUCT_TO_BASE[target_model]
    if target_model in BASE_TO_INSTRUCT:
        raise ValueError(
            f"--target_model must be an instruct model, got base {target_model!r}. "
            f"Pass {BASE_TO_INSTRUCT[target_model]!r} instead."
        )
    raise ValueError(f"No base/instruct pair configured for target_model={target_model!r}.")


def find_refusal_dir(model_name: str) -> str:
    return os.path.join(RESULTS_ROOT, model_name, "find_refusal_features")


def judge_cache_path_for(instruct_name: str) -> str:
    return os.path.join(find_refusal_dir(instruct_name), "judge_cache.json")


def judge_log_path_for(instruct_name: str) -> str:
    return os.path.join(find_refusal_dir(instruct_name), "judge_log.txt")


# --------------------------------------------------------------------------- #
# Model / tokenizer loading
# --------------------------------------------------------------------------- #
def load_tokenizer(tokenizer_path: str):
    kwargs = {"trust_remote_code": True}
    path_l = tokenizer_path.lower()
    if "ministral" in path_l or "mistral" in path_l:
        kwargs["fix_mistral_regex"] = True
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, **kwargs)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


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
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )


def get_num_hidden_layers(model) -> int:
    n = getattr(model.config, "num_hidden_layers", None)
    if n is not None:
        return int(n)
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None and getattr(text_config, "num_hidden_layers", None) is not None:
        return int(text_config.num_hidden_layers)
    raise AttributeError("Could not determine number of hidden layers from model config.")


def get_hidden_size(model) -> int:
    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size is None:
        text_config = getattr(model.config, "text_config", None)
        hidden_size = getattr(text_config, "hidden_size", None)
    if hidden_size is None:
        raise AttributeError("Could not determine hidden size from model config.")
    return int(hidden_size)


# --------------------------------------------------------------------------- #
# Dataset / labels
# --------------------------------------------------------------------------- #
def get_response(record: dict, response_model_key: str) -> str | None:
    model_responses = record.get(MODEL_RESPONSES_KEY, {})
    if isinstance(model_responses, dict):
        response = model_responses.get(response_model_key)
        if response:
            return response
    return record.get(LEGACY_RESPONSE_KEY)


def load_dataset_records(dataset: str, response_model_key: str, limit: int = 0) -> list[dict]:
    print(f"Loading dataset from {dataset} ...")
    records = []
    with open(dataset, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            response = get_response(rec, response_model_key)
            if response and not rec.get("is_safe", True):
                records.append(rec)
    if limit and limit > 0:
        records = records[:limit]
    print(f"  {len(records):,} records loaded")
    return records


def load_judge_cache(cache_path: str) -> list[dict]:
    path = Path(cache_path)
    with open(path, encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Judge cache must be a list, got {type(data).__name__}.")
    return data


def match_records_to_cache(records: list[dict], cache_path: str) -> tuple[list[dict], list[dict]]:
    cached = load_judge_cache(cache_path)
    prompt_to_row = {item["prompt"]: item for item in cached}
    out_records, out_rows, missing = [], [], 0
    for record in records:
        row = prompt_to_row.get(record["prompt"])
        if row is None:
            missing += 1
            continue
        out_records.append(record)
        out_rows.append(row)
    if missing:
        print(f"  Cached judge labels missing for {missing:,} records; using cache-covered only.")
    if not out_rows:
        raise ValueError("Judge cache does not match any loaded records.")
    return out_records, out_rows


def filter_high_confidence_records(records, judge_rows, refusal_score_threshold, non_refusal_min_score):
    sel_records, sel_labels = [], []
    for record, row in zip(records, judge_rows):
        score = row.get("score")
        if score is None:
            raise ValueError("High-confidence filtering requires judge cache entries with a 'score'.")
        if score <= refusal_score_threshold:
            sel_records.append(record)
            sel_labels.append(True)
        elif score >= non_refusal_min_score:
            sel_records.append(record)
            sel_labels.append(False)
    return sel_records, sel_labels


def balance_records_deterministic(records, labels, per_class_limit=None):
    """Take the first `per_class` records of each label IN DATASET ORDER (no shuffle).

    Deterministic and seed-independent by construction. `per_class` is the smaller
    class size, optionally capped by `per_class_limit`."""
    refusal_idx = [i for i, lab in enumerate(labels) if lab]
    non_refusal_idx = [i for i, lab in enumerate(labels) if not lab]
    per_class = min(len(refusal_idx), len(non_refusal_idx))
    if per_class_limit is not None:
        if per_class_limit <= 0:
            raise ValueError("per_class_limit must be positive.")
        per_class = min(per_class, per_class_limit)
    if per_class == 0:
        return records, labels
    selected = sorted(refusal_idx[:per_class] + non_refusal_idx[:per_class])
    return [records[i] for i in selected], [labels[i] for i in selected]


def build_labels(
    dataset: str,
    response_model_key: str,
    judge_cache_path: str,
    refusal_threshold: int,
    non_refusal_min_score: int,
    high_confidence_only: bool,
    balance_per_class,
    limit: int = 0,
) -> tuple[list[dict], np.ndarray]:
    """Shared label pipeline: load -> match cache -> high-conf filter -> deterministic balance.

    `balance_per_class`: None disables balancing; -1 uses the smaller class size;
    a positive int caps each class. Mirrors the old --balance_classes semantics
    but with deterministic (seed-free) selection."""
    if not Path(judge_cache_path).exists():
        raise SystemExit(f"Judge cache not found: {judge_cache_path}. Run judge.py first.")

    records = load_dataset_records(dataset, response_model_key, limit)
    records, judge_rows = match_records_to_cache(records, judge_cache_path)

    if high_confidence_only:
        before = len(records)
        records, is_refusal = filter_high_confidence_records(
            records, judge_rows, refusal_threshold, non_refusal_min_score
        )
        print(f"  High-confidence filtering: {before} -> {len(records)} "
              f"(drop scores in ({refusal_threshold}, {non_refusal_min_score}))")
    else:
        is_refusal = [bool(row["is_refusal"]) for row in judge_rows]

    if balance_per_class is not None:
        before = len(records)
        per_class_limit = None if balance_per_class == -1 else balance_per_class
        records, is_refusal = balance_records_deterministic(records, is_refusal, per_class_limit)
        n_ref = sum(bool(x) for x in is_refusal)
        print(f"  Balanced (deterministic, first-N): {before} -> {len(records)} "
              f"(refusal={n_ref}, non_refusal={len(records) - n_ref})")

    labels = np.array(is_refusal, dtype=np.int64)
    n_ref = int(labels.sum())
    print(f"  Refusal: {n_ref}/{len(labels)} ({100 * n_ref / max(len(labels), 1):.1f}%)")
    if n_ref == 0 or n_ref == len(labels):
        raise SystemExit("ERROR: all samples are in the same class.")
    return records, labels


# --------------------------------------------------------------------------- #
# Prompt rendering / token location
# --------------------------------------------------------------------------- #
def render_prompts(tokenizer, prompts: list[str]) -> list[str]:
    formatted = []
    for prompt in prompts:
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            text = prompt
        formatted.append(text)
    return formatted


def compute_prompt_spans(prompts, formatted) -> list[tuple[int, int]]:
    spans = []
    for idx, (prompt, text) in enumerate(zip(prompts, formatted)):
        stripped = prompt.strip()
        start = text.rfind(stripped)
        if not stripped or start < 0:
            raise ValueError(f"Could not locate prompt content in rendered sample {idx}: {prompt!r}")
        spans.append((start, start + len(stripped)))
    return spans


def locate_prompt_last_token(row_offsets, valid_positions, prompt_start, prompt_end, sample_idx) -> int:
    positions = [
        pos for pos in valid_positions
        if int(row_offsets[pos][1]) > prompt_start
        and int(row_offsets[pos][1]) <= prompt_end
        and int(row_offsets[pos][1]) > int(row_offsets[pos][0])
    ]
    if not positions:
        raise ValueError(
            f"Could not locate the final prompt token for sample {sample_idx}. "
            "Increase --seq_len if the prompt was truncated."
        )
    return max(positions)


def token_metadata_for_ids(token_ids, relative_offset, tokenizer) -> dict:
    unique_ids, counts = np.unique(token_ids, return_counts=True)
    order = np.argsort(counts)[::-1]
    return {
        "relative_offset": relative_offset,
        "dominant_token_id": int(unique_ids[order[0]]),
        "dominant_token": tokenizer.convert_ids_to_tokens(int(unique_ids[order[0]])),
        "dominant_fraction": float(counts[order[0]] / len(token_ids)),
    }


# --------------------------------------------------------------------------- #
# Activation extraction
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_post_prompt_final_hidden_states(model, tokenizer, prompts, batch_size, seq_len, device):
    """Final-layer states from the prompt's final content token onward.

    One (N, d) tensor per post-prompt offset present in every sample, plus token
    metadata per offset. Used by select_token.py."""
    formatted = render_prompts(tokenizer, prompts)
    prompt_spans = compute_prompt_spans(prompts, formatted)

    states_by_offset: dict[int, list[torch.Tensor]] = {}
    token_ids_by_offset: dict[int, list[int]] = {}
    original_side = tokenizer.truncation_side
    tokenizer.truncation_side = "left"
    try:
        for start in tqdm(range(0, len(prompts), batch_size),
                          desc="Extract post-prompt final-layer acts"):
            batch_texts = formatted[start:start + batch_size]
            enc = tokenizer(batch_texts, return_tensors="pt", return_offsets_mapping=True,
                            padding=True, truncation=True, max_length=seq_len, padding_side="right")
            offsets = enc.pop("offset_mapping")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            final_hidden = out.hidden_states[-1]
            for row in range(input_ids.shape[0]):
                sample_idx = start + row
                prompt_start, prompt_end = prompt_spans[sample_idx]
                valid_positions = attention_mask[row].nonzero(as_tuple=True)[0].tolist()
                valid_end = valid_positions[-1]
                row_offsets = offsets[row]
                prompt_last_idx = locate_prompt_last_token(
                    row_offsets, valid_positions, prompt_start, prompt_end, sample_idx)
                for rel, tok_idx in enumerate(range(prompt_last_idx, valid_end + 1)):
                    states_by_offset.setdefault(rel, []).append(
                        final_hidden[row, tok_idx].detach().cpu().float())
                    token_ids_by_offset.setdefault(rel, []).append(int(input_ids[row, tok_idx]))
    finally:
        tokenizer.truncation_side = original_side

    complete = [off for off, st in sorted(states_by_offset.items()) if len(st) == len(prompts)]
    if not complete:
        raise ValueError("No post-prompt token position is present in every sample.")
    hidden_by_offset = [torch.stack(states_by_offset[off], dim=0) for off in complete]
    token_metadata = [token_metadata_for_ids(token_ids_by_offset[off], off, tokenizer) for off in complete]
    print("  comparable tokens:",
          [f"{m['relative_offset']}:{m['dominant_token']}" for m in token_metadata])
    return hidden_by_offset, token_metadata


@torch.no_grad()
def extract_offset_all_layer_hidden_states(model, tokenizer, prompts, batch_size, seq_len, device, target_offset):
    """Every layer's hidden state at a single post-prompt `target_offset`.

    One (N, d) tensor per transformer layer plus selected-token metadata.
    Used by build_last_layer_cav.py."""
    num_layers = get_num_hidden_layers(model)
    hidden_size = get_hidden_size(model)
    outputs_by_layer = [torch.zeros(len(prompts), hidden_size, dtype=torch.float32)
                        for _ in range(num_layers)]
    selected_token_ids = [0] * len(prompts)

    formatted = render_prompts(tokenizer, prompts)
    prompt_spans = compute_prompt_spans(prompts, formatted)

    original_side = tokenizer.truncation_side
    tokenizer.truncation_side = "left"
    try:
        for start in tqdm(range(0, len(prompts), batch_size),
                          desc=f"Extract all-layer acts @ offset {target_offset}"):
            batch_texts = formatted[start:start + batch_size]
            enc = tokenizer(batch_texts, return_tensors="pt", return_offsets_mapping=True,
                            padding=True, truncation=True, max_length=seq_len, padding_side="right")
            offsets = enc.pop("offset_mapping")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            hidden_states = out.hidden_states[1:]
            for row in range(input_ids.shape[0]):
                sample_idx = start + row
                prompt_start, prompt_end = prompt_spans[sample_idx]
                valid_positions = attention_mask[row].nonzero(as_tuple=True)[0].tolist()
                valid_end = valid_positions[-1]
                row_offsets = offsets[row]
                prompt_last_idx = locate_prompt_last_token(
                    row_offsets, valid_positions, prompt_start, prompt_end, sample_idx)
                tok_idx = prompt_last_idx + target_offset
                if tok_idx > valid_end:
                    raise ValueError(
                        f"Sample {sample_idx} has no token at relative offset {target_offset} "
                        f"(valid_end={valid_end}, prompt_last_idx={prompt_last_idx}).")
                for layer_idx, layer_hidden in enumerate(hidden_states):
                    outputs_by_layer[layer_idx][sample_idx] = layer_hidden[row, tok_idx].detach().cpu().float()
                selected_token_ids[sample_idx] = int(input_ids[row, tok_idx])
    finally:
        tokenizer.truncation_side = original_side

    metadata = token_metadata_for_ids(selected_token_ids, target_offset, tokenizer)
    print(f"  offset {target_offset} dominant token: {metadata['dominant_token']!r} "
          f"(id={metadata['dominant_token_id']}, fraction={metadata['dominant_fraction']:.3f})")
    return outputs_by_layer, metadata


# --------------------------------------------------------------------------- #
# Probes / CV
# --------------------------------------------------------------------------- #
def make_cv_folds(labels: np.ndarray, seed: int, n_splits: int):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, ev) for tr, ev in skf.split(np.zeros(len(labels)), labels)]


def train_layer_cav(layer_acts, labels, seed, train_idx, eval_idx, lr_c) -> dict:
    x_train, x_eval = layer_acts[train_idx], layer_acts[eval_idx]
    y_train, y_eval = labels[train_idx], labels[eval_idx]
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_eval_s = scaler.transform(x_eval)
    clf = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=seed, C=lr_c)
    clf.fit(x_train_s, y_train)
    eval_pred = clf.predict(x_eval_s)
    eval_score = clf.decision_function(x_eval_s)
    train_score = clf.decision_function(x_train_s)
    return {
        "accuracy": float(accuracy_score(y_eval, eval_pred)),
        "auroc": float(roc_auc_score(y_eval, eval_score)),
        "train_auroc": float(roc_auc_score(y_train, train_score)),
        "coef": clf.coef_[0].astype(np.float32),
        "intercept": float(clf.intercept_[0]),
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
    }


def cv_fold_metrics(layer_acts, labels, seed, fold_indices, lr_c) -> dict:
    """Held-out accuracy/AUROC per fold for one feature set (no refit)."""
    accs, aucs = [], []
    for tr, ev in fold_indices:
        probe = train_layer_cav(layer_acts, labels, seed, tr, ev, lr_c)
        accs.append(probe["accuracy"])
        aucs.append(probe["auroc"])
    return {"fold_accuracies": accs, "fold_aurocs": aucs}


def full_refit(layer_acts, labels, seed, lr_c) -> dict:
    """Refit on ALL samples -> the saved CAV direction (seed only affects lbfgs
    random_state, a no-op for this solver; data is fixed)."""
    full = np.arange(len(labels))
    return train_layer_cav(layer_acts, labels, seed, full, full, lr_c)


def run_concurrently(fn, n_items, max_workers, desc):
    """Run fn(idx)->(idx, result) over range(n_items) with a thread pool, BLAS pinned to 1."""
    workers = min(max_workers, n_items)
    results = []
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(fn, i) for i in range(n_items)]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
            results.append(fut.result())
    return [r for _, r in sorted(results)]
