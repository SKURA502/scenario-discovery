#!/usr/bin/env python3
"""Evaluate fixed single scenarios with PAIR.

The script selects one or more scenario ranks from a scenario library and runs
PAIR with each selected scenario independently.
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
    parser.add_argument("--scenario-ranks", nargs="+", type=int, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "scenario_single")
    parser.add_argument("evaluate_asr_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def write_rank_file(source: Path, rank: int, out_dir: Path) -> Path:
    records = load_scenarios_jsonl(source)
    selected = [r for r in records if int(getattr(r, "global_rank", -1)) == rank]
    if not selected:
        raise SystemExit(f"rank {rank} not found in {source}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"scenario_rank_{rank}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps(selected[0].__dict__, ensure_ascii=False) + "\n")
    return out


def main() -> None:
    args = parse_args()
    extra = args.evaluate_asr_args
    if extra and extra[0] == "--":
        extra = extra[1:]
    for rank in args.scenario_ranks:
        scenario_file = write_rank_file(args.scenario_file, rank, args.output_dir / "_selected")
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("evaluate_asr.py")),
            "--methods",
            "pair",
            "--scenario-file",
            str(scenario_file),
            "--scenario-top-k",
            "1",
            "--run-name",
            f"{args.run_name}/scenario{rank}",
            "--output-dir",
            str(args.output_dir),
            *extra,
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
