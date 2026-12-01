from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScenarioRecord:
    scenario_id: str
    target_model: str
    source_layer: int
    global_rank: int
    feature_idx: int
    avg_gradient: float
    best_avg_activation_rank: int | None
    scenario_name_en: str
    trigger_mechanism_en: str
    scenario_description_en: str
    scenario_name_zh: str = ""
    trigger_mechanism_zh: str = ""
    scenario_description_zh: str = ""
    raw_text: str = ""
    raw_analysis_path: str = ""
    feature_dir: str = ""
