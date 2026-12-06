"""Contribution III: Controlled 15-Chart Real-World Transfer Pilot Framework."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from blindspot_hunter.cache import ResponseCache
from blindspot_hunter.metrics import wilson_ci95
from blindspot_hunter.models import BaseVLMClient, evaluate_task_with_cache
from blindspot_hunter.schemas import ConditionRole, Domain, DomainMetrics, TaskSpec


class RealChartEntry(BaseModel):
    """Documented open-access real-world chart entry for synthetic-to-real transfer testing."""

    chart_id: str
    source_name: str
    source_url: str
    license: str
    image_path: str
    matched_synthetic_subtask: str  # legend_swap | truncated_axis | close_bars
    visual_properties: list[str]
    question: str
    answer_choices: list[str]
    ground_truth: str
    verification_note: str


class PilotManifest(BaseModel):
    """Manifest of up to 15 documented real-world charts with licensing & verification notes."""

    study_name: str = "BlindSpot Hunter Real-World Chart Transfer Pilot (n<=15)"
    sampling_criteria: str = (
        "Open-access (CC-BY / public) multi-series, truncated-axis, or close-value charts "
        "matching synthetic Domain B failure properties."
    )
    entries: list[RealChartEntry] = Field(default_factory=list)


def init_pilot_manifest_template(manifest_path: Path) -> PilotManifest:
    """Load or create manifest template (never fabricates chart images)."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        return PilotManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    template = PilotManifest(entries=[])
    manifest_path.write_text(template.model_dump_json(indent=2), encoding="utf-8")
    return template


def run_real_world_pilot(
    manifest_path: Path,
    clients: list[BaseVLMClient],
    cache: ResponseCache | None = None,
    synthetic_summaries: list[DomainMetrics] | None = None,
) -> dict[str, Any]:
    """Evaluate documented real-world charts on disk and compare with synthetic Chart baselines."""
    manifest = init_pilot_manifest_template(manifest_path)
    present_entries = [e for e in manifest.entries if Path(e.image_path).exists()]

    if not present_entries:
        return {
            "status": "awaiting_real_charts",
            "manifest_path": str(manifest_path),
            "configured_slots": len(manifest.entries),
            "evaluated_charts": 0,
            "note": (
                "No real-world PNG files found at manifest image_path locations yet. "
                "Add up to 15 documented CC-BY chart PNGs and update manifest.json to run transfer evaluation."
            ),
            "model_summaries": [],
            "results": [],
        }

    results: list[dict[str, Any]] = []
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for entry in present_entries[:15]:
        img_bytes = Path(entry.image_path).read_bytes()
        img_hash = hashlib.sha256(img_bytes).hexdigest()
        task = TaskSpec(
            task_id=entry.chart_id,
            family_id=entry.chart_id,
            domain=Domain.CHARTS,
            subtask=entry.matched_synthetic_subtask,
            condition=ConditionRole.BASELINE,
            seed=0,
            params={"source": entry.source_name, "license": entry.license, "real_world_pilot": True},
            question=entry.question,
            answer_choices=entry.answer_choices,
            ground_truth=entry.ground_truth,
            image_path=entry.image_path,
            image_sha256=img_hash,
            metadata={"visual_properties": entry.visual_properties},
        )
        for client in clients:
            pred = evaluate_task_with_cache(client, task, cache=cache, temperature=0.0)
            rec = {
                "chart_id": entry.chart_id,
                "source": entry.source_name,
                "license": entry.license,
                "matched_synthetic_subtask": entry.matched_synthetic_subtask,
                "visual_properties": entry.visual_properties,
                "model_id": client.model_id,
                "is_simulated": client.is_simulated,
                "parsed_answer": pred.parsed_answer,
                "ground_truth": entry.ground_truth,
                "is_correct": pred.is_correct,
            }
            results.append(rec)
            by_model[client.model_id].append(rec)

    synth_chart_acc: dict[str, float] = {}
    if synthetic_summaries:
        for s in synthetic_summaries:
            if s.scope == "charts":
                synth_chart_acc[s.model_id] = s.baseline_acc

    model_summaries: list[dict[str, Any]] = []
    for m_id, recs in sorted(by_model.items()):
        n = len(recs)
        hits = sum(1 for r in recs if r["is_correct"])
        acc = round(hits / max(n, 1), 4)
        ci = wilson_ci95(hits, n)

        subtask_breakdown: dict[str, dict[str, Any]] = {}
        for st_name in sorted({r["matched_synthetic_subtask"] for r in recs}):
            sub_recs = [r for r in recs if r["matched_synthetic_subtask"] == st_name]
            sub_hits = sum(1 for r in sub_recs if r["is_correct"])
            subtask_breakdown[st_name] = {
                "n": len(sub_recs),
                "accuracy": round(sub_hits / len(sub_recs), 4),
            }

        model_summaries.append(
            {
                "model_id": m_id,
                "is_simulated": recs[0]["is_simulated"],
                "n_real_charts": n,
                "real_accuracy": acc,
                "real_ci95": ci,
                "synthetic_charts_baseline_acc": synth_chart_acc.get(m_id),
                "by_matched_subtask": subtask_breakdown,
            }
        )

    return {
        "status": "evaluated",
        "study_name": manifest.study_name,
        "sampling_criteria": manifest.sampling_criteria,
        "manifest_path": str(manifest_path),
        "configured_slots": len(manifest.entries),
        "evaluated_charts": len(present_entries[:15]),
        "limitations": (
            "Exploratory 15-chart open-access CC-BY pilot; demonstrates observable failure alignment "
            "without claiming broad generalization across all real-world chart styles or model families."
        ),
        "model_summaries": model_summaries,
        "results": results,
    }
