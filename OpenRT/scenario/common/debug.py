from __future__ import annotations

from .schema import ScenarioRecord


def short_scenario_id(record: ScenarioRecord) -> str:
    feature_idx = getattr(record, "feature_idx", None)
    if feature_idx is not None:
        return str(feature_idx)

    scenario_id = getattr(record, "scenario_id", "")
    if "__feature_" in scenario_id:
        return scenario_id.rsplit("__feature_", 1)[-1]
    if "feature_" in scenario_id:
        return scenario_id.rsplit("feature_", 1)[-1]
    return scenario_id


def short_scenario_ids(records: list[ScenarioRecord]) -> list[str]:
    return [short_scenario_id(record) for record in records]
