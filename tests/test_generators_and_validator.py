"""Tests for Topology & Chart generators, causal invariants, and independent validator."""

from pathlib import Path

from blindspot_hunter.interventions import (
    CHART_SUBTASKS,
    TOPOLOGY_SUBTASKS,
    build_chart_family,
    build_topology_family,
    generate_dataset,
)


def test_topology_causal_invariants(tmp_path: Path) -> None:
    for idx, subtask in enumerate(TOPOLOGY_SUBTASKS):
        fam = build_topology_family(idx, subtask, seed=100 + idx, output_dir=tmp_path)
        assert fam.intervention_valid, f"{subtask} invalid: {fam.validation_notes}"
        assert fam.baseline.ground_truth != fam.meaningful.ground_truth
        assert fam.baseline.ground_truth == fam.nuisance.ground_truth
        assert fam.baseline.image_sha256 != fam.meaningful.image_sha256
        assert fam.baseline.image_sha256 != fam.nuisance.image_sha256


def test_chart_causal_invariants_and_no_ocr_shortcut(tmp_path: Path) -> None:
    for idx, subtask in enumerate(CHART_SUBTASKS):
        fam = build_chart_family(idx, subtask, seed=200 + idx, output_dir=tmp_path)
        assert fam.intervention_valid, f"{subtask} invalid: {fam.validation_notes}"
        assert fam.baseline.ground_truth != fam.meaningful.ground_truth
        assert fam.baseline.ground_truth == fam.nuisance.ground_truth
        assert fam.baseline.metadata.get("ocr_labels_omitted") is True


def test_validator_rejects_invalid_candidates(tmp_path: Path) -> None:
    ds = generate_dataset(tmp_path, families_per_subtask=1, base_seed=42, include_stress_rejections=True)
    assert len(ds["accepted_families"]) == 6
    assert len(ds["rejected_candidates"]) >= 3
    assert ds["diversity_audit"]["unique_image_ratio"] == 1.0
    rej_ids = {r["family_id"] for r in ds["rejected_candidates"]}
    assert "topo_gap_vs_connected_991" in rej_ids
    assert "topo_intersection_vs_nearmiss_992" in rej_ids
    assert "chart_close_bars_993" in rej_ids
