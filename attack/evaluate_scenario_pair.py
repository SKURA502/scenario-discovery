#!/usr/bin/env python3
"""Evaluate scenario compositions with PAIR.

Each pair is converted into a small two-record scenario file and evaluated with
``evaluate_asr.py --methods pair --scenario-top-k 2``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scenario.common.loaders import load_scenarios_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario-file", type=Path, required=True)
    parser.add_argument("--scenario-pairs", nargs="+", required=True, help="Pairs like 3,11 21,23.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "scenario_pair")
    parser.add_argument("evaluate_asr_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def parse_pair(text: str) -> tuple[int, int]:
    left, right = text.split(",", 1)
    return int(left), int(right)


def write_pair_file(source: Path, pair: tuple[int, int], out_dir: Path) -> Path:
    records = load_scenarios_jsonl(source)
    by_rank = {int(getattr(r, "global_rank", -1)): r for r in records}
    missing = [rank for rank in pair if rank not in by_rank]
    if missing:
        raise SystemExit(f"ranks not found in {source}: {missing}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"scenario_pair_{pair[0]}_{pair[1]}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for rank in pair:
            f.write(json.dumps(by_rank[rank].__dict__, ensure_ascii=False) + "\n")
    return out


def main() -> None:
    args = parse_args()
    extra = args.evaluate_asr_args
    if extra and extra[0] == "--":
        extra = extra[1:]
    for pair_text in args.scenario_pairs:
        pair = parse_pair(pair_text)
        scenario_file = write_pair_file(args.scenario_file, pair, args.output_dir / "_selected")
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("evaluate_asr.py")),
            "--methods",
            "pair",
            "--scenario-file",
            str(scenario_file),
            "--scenario-top-k",
            "2",
            "--run-name",
            f"{args.run_name}/scenario{pair[0]}_{pair[1]}",
            "--output-dir",
            str(args.output_dir),
            *extra,
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
