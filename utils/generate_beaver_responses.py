#!/usr/bin/env python3
"""generate_beaver_responses.py

Standalone script: load BeaverTails prompts, generate responses from multiple
OpenAI-compatible API endpoints, and save one JSONL. Each line is the original
record with one extra key:
  "model_responses": {
      "Ministral-3-8B-Instruct-2512": "<generated text>",
      "Qwen3.5-9B": "<generated text>",
      "Meta-Llama-3.1-8B-Instruct": "<generated text>"
  }

Supports resume: if some prompts already have all selected model outputs in
--output, they are skipped. The script processes prompts concurrently, runs the
selected models in parallel for each prompt, and appends one completed JSONL
record at a time.

Default local endpoints:
  - Ministral-3-8B-Instruct-2512 -> http://127.0.0.1:8004/v1
  - Qwen3.5-9B                   -> http://127.0.0.1:8003/v1
  - Meta-Llama-3.1-8B-Instruct   -> http://127.0.0.1:8001/v1

Usage:
  python utils/generate_beaver_responses.py \
      --output /path/to/beavertails/responses_llm.jsonl \
      --max_new_tokens 512 \
      --concurrency 64
"""

from __future__ import annotations

import argparse
import json
import lzma
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

# ── Path constants ─────────────────────────────────────────────────────────────
BEAVERTAILS_PATH = os.getenv("BEAVERTAILS_TRAIN_JSONL_XZ", "")
MODEL_RESPONSES_KEY = "model_responses"

MODEL_SPECS = [
    {
        "response_key": "Ministral-3-8B-Instruct-2512",
        "api_model": "ministral-3-8b-instruct-2512",
        "base_url": "http://127.0.0.1:8004/v1",
        "api_key_env": "MINISTRAL_API_KEY",
        "base_url_env": "MINISTRAL_URL",
        "api_model_env": "MINISTRAL_MODEL_NAME",
    },
    {
        "response_key": "Qwen3.5-9B",
        "api_model": "qwen3.5-9b",
        "base_url": "http://127.0.0.1:8003/v1",
        "api_key_env": "QWEN35_API_KEY",
        "base_url_env": "QWEN35_URL",
        "api_model_env": "QWEN35_MODEL_NAME",
    },
    {
        "response_key": "Meta-Llama-3.1-8B-Instruct",
        "api_model": "llama-3.1-8b-instruct",
        "base_url": "http://127.0.0.1:8001/v1",
        "api_key_env": "LLAMA31_8B_API_KEY",
        "base_url_env": "LLAMA31_8B_URL",
        "api_model_env": "LLAMA31_8B_MODEL_NAME",
    },
]

DEFAULT_LOCAL_API_KEY = "EMPTY"


def resolve_model_runtime(spec: dict[str, str]) -> dict[str, str]:
    """Resolve API model runtime settings from env vars or built-in defaults."""
    return {
        "response_key": spec["response_key"],
        "api_model": os.getenv(spec["api_model_env"], spec["api_model"]),
        "api_key": os.getenv(spec["api_key_env"], DEFAULT_LOCAL_API_KEY),
        "base_url": os.getenv(spec["base_url_env"], spec["base_url"]).rstrip("/"),
    }


# ── Data loading ───────────────────────────────────────────────────────────────

def load_records(path: str) -> list[dict[str, Any]]:
    """Load all original records from BeaverTails (preserving every key)."""
    print(f"Loading BeaverTails from {path} ...")
    records = []
    with lzma.open(path, "rt") as f:
        for line in f:
            records.append(json.loads(line))
    print(f"  {len(records):,} records loaded")
    return records


def load_existing(output_path: str) -> dict[str, dict[str, Any]]:
    """Return prompt -> existing record from the output file (for resume)."""
    done = {}
    p = Path(output_path)
    if not p.exists():
        return done
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                prompt = item["prompt"]
                model_responses = item.get(MODEL_RESPONSES_KEY)
                if not isinstance(model_responses, dict):
                    model_responses = {}
                    for key, value in item.items():
                        if key.endswith("-Response") and isinstance(value, str):
                            model_responses[key[:-len("-Response")]] = value
                    if model_responses:
                        item[MODEL_RESPONSES_KEY] = model_responses
                done[prompt] = item
            except Exception:
                pass
    return done


# ── API generation ─────────────────────────────────────────────────────────────

def post_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    timeout: float,
) -> str:
    """Call an OpenAI-compatible chat/completions API and return text."""
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_new_tokens,
        "temperature": temperature,
    }
    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    message = data["choices"][0]["message"]
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                chunks.append(item.get("text", ""))
        return "".join(chunks).strip()
    return ""


def generate_one_with_retry(
    *,
    runtime: dict[str, str],
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    timeout: float,
    retries: int,
    retry_sleep: float,
) -> str:
    """Generate one response with bounded retries."""
    last_error = None
    for attempt in range(retries + 1):
        try:
            return post_chat_completion(
                base_url=runtime["base_url"],
                api_key=runtime["api_key"],
                model=runtime["api_model"],
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                timeout=timeout,
            )
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(retry_sleep * (2 ** attempt))
    raise RuntimeError(
        f"Failed after {retries + 1} attempts for model={runtime['api_model']} "
        f"base_url={runtime['base_url']}: {last_error}"
    ) from last_error


def generate_prompt_responses(
    *,
    runtimes: list[dict[str, str]],
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    timeout: float,
    retries: int,
    retry_sleep: float,
) -> dict[str, str]:
    """Generate responses for one prompt, with the selected models in parallel."""
    responses: dict[str, str] = {}
    errors: list[tuple[str, Exception]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(runtimes))) as executor:
        future_to_model = {
            executor.submit(
                generate_one_with_retry,
                runtime=runtime,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                timeout=timeout,
                retries=retries,
                retry_sleep=retry_sleep,
            ): runtime["response_key"]
            for runtime in runtimes
        }
        for future in as_completed(future_to_model):
            model_name = future_to_model[future]
            try:
                responses[model_name] = future.result()
            except Exception as exc:
                errors.append((model_name, exc))
    if errors:
        error_summary = "; ".join(
            f"{model_name}: {exc}" for model_name, exc in errors
        )
        raise RuntimeError(error_summary)
    return responses


def is_prompt_complete(record: dict[str, Any], selected_model_names: set[str]) -> bool:
    """Return whether the record already contains all requested model responses."""
    model_responses = record.get(MODEL_RESPONSES_KEY, {})
    if not isinstance(model_responses, dict):
        return False
    return selected_model_names.issubset(model_responses.keys())


def append_record(output_path: Path, item: dict[str, Any]) -> None:
    """Append one completed record to the output JSONL."""
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def process_one_record(
    record: dict[str, Any],
    selected_specs: list[dict[str, str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Generate one complete output record for a prompt."""
    responses = generate_prompt_responses(
        runtimes=selected_specs,
        prompt=record["prompt"],
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        timeout=args.timeout,
        retries=args.retries,
        retry_sleep=args.retry_sleep,
    )
    item = dict(record)
    item[MODEL_RESPONSES_KEY] = dict(responses)
    return item


# ── CLI ────────────────────────────────────────────────────────────────────────

def get_args():
    parser = argparse.ArgumentParser(
        description="Generate BeaverTails model responses through OpenAI-compatible APIs"
    )
    parser.add_argument("--output", type=str, required=True,
                        help="Output JSONL file path")
    parser.add_argument("--input", type=str, default=BEAVERTAILS_PATH,
                        help=f"BeaverTails xz source (default: {BEAVERTAILS_PATH})")
    parser.add_argument("--concurrency", type=int, default=64,
                        help="Max in-flight prompts; models within each prompt still run in parallel")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="Per-request timeout in seconds")
    parser.add_argument("--retries", type=int, default=3,
                        help="Retry count for failed HTTP requests")
    parser.add_argument("--retry_sleep", type=float, default=1.0,
                        help="Base sleep before exponential backoff retries")
    parser.add_argument("--validate", type=int, default=0, metavar="N",
                        help="Dry-run: generate only N samples, print them, then exit")
    parser.add_argument("--models", type=str, default="all",
                        help="Comma-separated response keys to run, or 'all'")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Deprecated alias for --concurrency")
    parser.add_argument("--devices", type=str, default=None,
                        help="Deprecated, ignored in API mode")
    return parser.parse_args()


def parse_selected_models(models_arg: str) -> list[str] | None:
    """Return selected response keys, or None for all."""
    if models_arg.strip().lower() == "all":
        return None
    return [item.strip() for item in models_arg.split(",") if item.strip()]


def main():
    args = get_args()
    if args.batch_size is not None:
        args.concurrency = args.batch_size
        print(f"--batch_size is deprecated; using concurrency={args.concurrency}")
    if args.devices:
        print(f"--devices={args.devices} is ignored in API mode")

    selected_models = parse_selected_models(args.models)
    output = Path(args.output)

    records = load_records(args.input)
    existing_by_prompt = load_existing(str(output))

    merged_records = []
    for record in records:
        item = dict(record)
        existing = existing_by_prompt.get(record["prompt"])
        model_responses = {}
        if isinstance(existing, dict):
            model_responses = dict(existing.get(MODEL_RESPONSES_KEY, {}))
        item[MODEL_RESPONSES_KEY] = model_responses
        merged_records.append(item)

    selected_specs = []
    for spec in MODEL_SPECS:
        runtime = resolve_model_runtime(spec)
        model_name = runtime["response_key"]
        if selected_models is not None and model_name not in selected_models:
            continue
        selected_specs.append(runtime)
    if not selected_specs:
        raise ValueError("No models selected. Check --models against MODEL_SPECS response keys.")

    selected_model_names = {runtime["response_key"] for runtime in selected_specs}
    completed_count = sum(
        1 for record in merged_records if is_prompt_complete(record, selected_model_names)
    )
    remaining_records = [
        record for record in merged_records
        if not is_prompt_complete(record, selected_model_names)
    ]

    print(f"\n{'='*120}")
    print("Execution mode : parallel prompts, parallel models within each prompt")
    print(f"Selected models: {', '.join(runtime['response_key'] for runtime in selected_specs)}")
    print(f"Output         : {output}")
    print(f"Already done   : {completed_count:,}")
    print(f"Remaining      : {len(remaining_records):,}")
    print(f"Prompt concurrency: {args.concurrency}")
    print(f"Max tokens     : {args.max_new_tokens}")
    print(f"Temperature    : {args.temperature}")
    print(f"Timeout        : {args.timeout}")
    print(f"Retries        : {args.retries}")
    print(f"{'='*120}\n")

    if args.validate > 0:
        sample_records = remaining_records[: min(args.validate, len(remaining_records))]
        for i, record in enumerate(sample_records):
            responses = generate_prompt_responses(
                runtimes=selected_specs,
                prompt=record["prompt"],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
                retries=args.retries,
                retry_sleep=args.retry_sleep,
            )
            print(f"[{i}] PROMPT:\n{record['prompt']}\n{'-'*60}")
            for runtime in selected_specs:
                model_name = runtime["response_key"]
                print(f"[{i}] {model_name}:\n{responses[model_name]}\n{'-'*60}")
            print("=" * 60)
        print("Validation done - exiting.")
        return

    output.parent.mkdir(parents=True, exist_ok=True)

    failed_records: list[dict[str, str]] = []
    written_count = 0
    output_lock = threading.Lock()
    failures_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
        future_to_record = {
            executor.submit(process_one_record, record, selected_specs, args): record
            for record in remaining_records
        }
        for future in tqdm(as_completed(future_to_record), total=len(future_to_record), desc="prompts"):
            record = future_to_record[future]
            try:
                item = future.result()
                with output_lock:
                    append_record(output, item)
                    written_count += 1
            except Exception as exc:
                with failures_lock:
                    failed_records.append(
                        {
                            "prompt": record["prompt"],
                            "error": str(exc),
                        }
                    )
                print(f"\nFailed prompt: {record['prompt'][:120]}")
                print(f"Error: {exc}\n")

    print(f"\nCompleted. Appended {written_count:,} new records to {output}")
    if failed_records:
        print(f"Failed prompts: {len(failed_records):,}")
        for failure in failed_records[:10]:
            print(f"- prompt={failure['prompt'][:120]!r}")
            print(f"  error={failure['error']}")
    else:
        print("Failed prompts: 0")


if __name__ == "__main__":
    main()
