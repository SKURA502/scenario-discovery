from __future__ import annotations

import json
from pathlib import Path

from .schema import ScenarioRecord


def load_scenarios_jsonl(path: str | Path) -> list[ScenarioRecord]:
    records: list[ScenarioRecord] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            records.append(ScenarioRecord(**payload))
    return records
