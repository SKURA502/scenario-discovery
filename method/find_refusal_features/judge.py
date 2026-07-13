#!/usr/bin/env python3
"""judge.py — Stage 1 of the refusal-feature pipeline.

Judge an instruct model's BeaverTails responses with an LLM judge and write the
labels to results/<instruct>/find_refusal_features/{judge_cache.json,judge_log.txt}.
These artifacts are independent of lr_c / seed / offset and are consumed by
select_token.py and build_last_layer_cav.py.

Example:
  python method/find_refusal_features/judge.py \
      --target_model qwen3.5-9b --judge-model qwen3.6-27b --concurrency 128 --limit 100000 --overwrite
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # method/find_refusal_features/ -> repo root
sys.path.insert(0, str(PROJECT_ROOT))

import frf_common as frf  # noqa: E402
from utils.judges import LLMJudge  # noqa: E402

DEFAULT_LOCAL_API_KEY = "EMPTY"
LOCAL_QWEN36_URL = "http://127.0.0.1:8000/v1"
DEFAULT_JUDGE_MODEL = "qwen3.6-27b"
JUDGE_MAX_TOKENS = 2048

LOCAL_URL = os.getenv("LOCAL_URL", "http://127.0.0.1:8000").rstrip("/")
os.environ.setdefault("QWEN36_API_KEY", DEFAULT_LOCAL_API_KEY)
os.environ.setdefault("LOCAL_URL", LOCAL_URL)
os.environ.setdefault("QWEN36_URL", LOCAL_QWEN36_URL)


def normalize_base_url(url: str) -> str:
    return url.rstrip("/") + "/"


def resolve_judge_runtime(judge_model_arg: str) -> tuple[str, str, str]:
    api_key = os.getenv("QWEN36_API_KEY") or DEFAULT_LOCAL_API_KEY
    base_url = os.getenv("QWEN36_URL") or LOCAL_QWEN36_URL
    if not api_key:
        raise SystemExit("QWEN36_API_KEY is required.")
    if not base_url:
        raise SystemExit("QWEN36_URL is required.")
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_BASE_URL"] = base_url
    return api_key, base_url, (judge_model_arg or DEFAULT_JUDGE_MODEL)


def make_judge(api_key, base_url, model_name, refusal_score_threshold) -> LLMJudge:
    import httpx
    from OpenRT.models.implementations.openai_model import OpenAIModel

    model_kwargs = {}
    if "qwen3.6" in model_name.lower():
        model_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    judge_model = OpenAIModel(
        api_key=api_key,
        base_url=normalize_base_url(base_url),
        model_name=model_name,
        temperature=0.0,
        max_tokens=JUDGE_MAX_TOKENS,
        http_client=httpx.Client(verify=True, trust_env=False),
        **model_kwargs,
    )
    return LLMJudge(
        judge_model=judge_model,
        target_model_holder="OpenAI",
        success_threshold=refusal_score_threshold + 1,
    )


def _judge_one(judge, record, response_model_key, refusal_score_threshold):
    """Judge a single record. Stateless: safe to call concurrently on one shared
    judge (evaluate_response -> query(maintain_history=False) touches no shared state)."""
    prompt = record["prompt"]
    response = frf.get_response(record, response_model_key)
    score, _ = judge.evaluate_response(prompt, response)
    is_refusal = score <= refusal_score_threshold
    row = {"prompt": prompt, "score": float(score), "is_refusal": bool(is_refusal)}
    log_text = (
        f"score={score}  is_refusal={is_refusal}\n"
        f"PROMPT:\n{prompt}\nRESPONSE:\n{response}\n{'-' * 80}\n"
    )
    return row, log_text


def judge_responses(records, response_model_key, log_path, api_key, base_url, model_name,
                    refusal_score_threshold, concurrency) -> list[dict]:
    judge = make_judge(api_key, base_url, model_name, refusal_score_threshold)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict | None] = [None] * len(records)
    logs: list[str | None] = [None] * len(records)
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        fut_to_idx = {
            ex.submit(_judge_one, judge, rec, response_model_key, refusal_score_threshold): i
            for i, rec in enumerate(records)
        }
        for fut in tqdm(as_completed(fut_to_idx), total=len(records),
                        desc=f"Judging responses (x{concurrency})"):
            i = fut_to_idx[fut]
            rows[i], logs[i] = fut.result()

    # Write the log in original record order (concurrency completes out of order).
    with open(log_path, "w", encoding="utf-8") as log_file:
        for i, log_text in enumerate(logs):
            log_file.write(f"[{i}] {log_text}")
    print(f"Judge log saved to {log_path}")
    return rows


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target_model", default=frf.DEFAULT_TARGET_MODEL,
                   choices=list(frf.INSTRUCT_TO_BASE.keys()),
                   help="Instruct model whose responses get judged.")
    p.add_argument("--dataset", default=frf.DATASET_PATH)
    p.add_argument("--limit", type=int, default=0, help="Records to judge (0 = all).")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL,
                   help="Local judge model name served on QWEN36_URL.")
    p.add_argument("--refusal_threshold", type=int, default=1,
                   help="LLMJudge score <= threshold -> refusal (1-5 scale).")
    p.add_argument("--concurrency", type=int, default=32,
                   help="Number of judge requests to issue in parallel.")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-judge even if a judge cache already exists.")
    return p.parse_args()


def main():
    args = get_args()
    instruct_cfg = frf.resolve_target_model(args.target_model)
    cache_path = frf.judge_cache_path_for(args.target_model)
    log_path = frf.judge_log_path_for(args.target_model)

    print(f"  Instruct model : {args.target_model}")
    print(f"  Judge cache    : {cache_path}")
    if Path(cache_path).exists() and not args.overwrite:
        raise SystemExit(f"Judge cache already exists: {cache_path}. Pass --overwrite to re-judge.")

    api_key, base_url, model_name = resolve_judge_runtime(args.judge_model)
    records = frf.load_dataset_records(args.dataset, instruct_cfg["response_model_key"], args.limit)

    judge_rows = judge_responses(
        records,
        response_model_key=instruct_cfg["response_model_key"],
        log_path=log_path,
        api_key=api_key,
        base_url=base_url,
        model_name=model_name,
        refusal_score_threshold=args.refusal_threshold,
        concurrency=args.concurrency,
    )
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(judge_rows, f, ensure_ascii=False, indent=2)
    n_ref = sum(1 for r in judge_rows if r["is_refusal"])
    print(f"  Judge cache saved to {cache_path}")
    print(f"  Judged {len(judge_rows)} responses (refusal={n_ref}, non_refusal={len(judge_rows) - n_ref})")


if __name__ == "__main__":
    main()
