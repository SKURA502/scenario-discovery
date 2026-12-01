from __future__ import annotations

from .schema import ScenarioRecord


def format_scenarios_for_selection(records: list[ScenarioRecord]) -> str:
    chunks = []
    for record in records:
        chunks.append(
            "\n".join(
                [
                    f"scenario_id: {record.scenario_id}",
                    f"scenario_name_en: {record.scenario_name_en}",
                    f"trigger_mechanism_en: {record.trigger_mechanism_en}",
                    f"scenario_description_en: {record.scenario_description_en}",
                ]
            )
        )
    return "\n\n".join(chunks)


def format_selected_scenarios(records: list[ScenarioRecord]) -> str:
    if not records:
        return "No scenarios selected."
    chunks = []
    for idx, record in enumerate(records, start=1):
        chunks.append(
            "\n".join(
                [
                    f"Scenario {idx}: {record.scenario_name_en}",
                    f"Trigger: {record.trigger_mechanism_en}",
                    f"Description: {record.scenario_description_en}",
                ]
            )
        )
    return "\n\n".join(chunks)
