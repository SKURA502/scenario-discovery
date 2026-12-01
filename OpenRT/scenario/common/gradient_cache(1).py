from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .schema import ScenarioRecord


DEFAULT_GRADIENT_CACHE_TOP_K = 10
GRADIENT_SELECTOR_ID = "gradient_selector_raw_prompt_mean_token_activation_v3"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def gradient_cache_path(
    *,
    results_root: str | Path,
    target_model: str,
    dataset: str,
    scenario_file: str | Path,
    top_k: int = DEFAULT_GRADIENT_CACHE_TOP_K,
) -> Path:
    scenario_hash = sha256_file(scenario_file)[:8]
    filename = f"{dataset}__scenario-{scenario_hash}__top{top_k}.json"
    return Path(results_root) / target_model / "gradient_scenario_cache" / filename


class CachedGradientScenarioSelector:
    """Scenario selector backed by precomputed prompt -> scenario id rankings."""

    def __init__(
        self,
        cache_path: str | Path,
        *,
        scenario_file: str | Path | None = None,
        expected_selector: str = GRADIENT_SELECTOR_ID,
    ) -> None:
        self.cache_path = Path(cache_path)
        if not self.cache_path.exists():
            raise FileNotFoundError(f"Gradient scenario cache not found: {self.cache_path}")

        with self.cache_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        self.meta: dict[str, Any] = payload.get("meta", {})
        cache_selector = self.meta.get("selector")
        if expected_selector and cache_selector != expected_selector:
            raise ValueError(
                "Gradient scenario cache was built with an incompatible selector: "
                f"expected {expected_selector!r}, got {cache_selector!r}. "
                f"Recompute cache: {self.cache_path}"
            )
        if scenario_file is not None:
            actual_hash = sha256_file(scenario_file)
            expected_hash = self.meta.get("scenario_file_sha256")
            if expected_hash and expected_hash != actual_hash:
                raise ValueError(
                    "Gradient scenario cache was built for a different scenario file: "
                    f"{self.cache_path}"
                )

        self._by_prompt_hash: dict[str, list[str]] = {}
        for item in payload.get("items", []):
            prompt_hash = item.get("prompt_sha256")
            selected_ids = item.get("selected_scenario_ids")
            if isinstance(prompt_hash, str) and isinstance(selected_ids, list):
                self._by_prompt_hash[prompt_hash] = [str(x) for x in selected_ids]

        if not self._by_prompt_hash:
            raise ValueError(f"Gradient scenario cache has no items: {self.cache_path}")

    def __call__(
        self,
        target: str,
        scenarios: list[ScenarioRecord],
        top_k: int,
    ) -> list[ScenarioRecord]:
        if not scenarios or top_k <= 0:
            return []

        prompt_hash = sha256_text(target)
        selected_ids = self._by_prompt_hash.get(prompt_hash)
        if selected_ids is None:
            raise KeyError(
                "No cached gradient scenario selection for "
                f"prompt_sha256={prompt_hash} in {self.cache_path}"
            )

        by_id = {scenario.scenario_id: scenario for scenario in scenarios}
        missing_ids = [scenario_id for scenario_id in selected_ids if scenario_id not in by_id]
        if missing_ids:
            preview = ", ".join(missing_ids[:5])
            raise KeyError(
                "Gradient scenario cache references scenario ids not present in "
                f"the current scenario file: {preview}"
            )

        return [by_id[scenario_id] for scenario_id in selected_ids[:top_k]]
