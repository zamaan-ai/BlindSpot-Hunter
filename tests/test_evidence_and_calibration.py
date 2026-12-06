"""Verify Visual Evidence Verification (EVS/EAS), Confidence Calibration (ECE), and perceptual diff."""

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from blindspot_hunter.api import app
from blindspot_hunter.evidence import (
    classify_diagnostic_mechanism,
    evaluate_evidence_task,
    normalize_bbox,
    normalize_point,
    score_visual_evidence,
    summarize_evidence_records,
)
from blindspot_hunter.interventions import CHART_SUBTASKS, TOPOLOGY_SUBTASKS, build_chart_family, build_topology_family
from blindspot_hunter.models import build_vlm_client
from blindspot_hunter.validator import perceptual_image_diff, validate_family


def test_coordinate_scaling_determinism_and_trivial_box_rejection() -> None:
    reg = {"evidence_type": "bridge_gap", "bbox": [0.40, 0.42, 0.58, 0.58], "alt_bboxes": [], "anchor_point": [0.49, 0.50]}

    b_unit = normalize_bbox([0.42, 0.44, 0.56, 0.56])
    b_thousand = normalize_bbox([420, 440, 560, 560])
    assert b_unit == b_thousand == [0.42, 0.44, 0.56, 0.56]
    assert normalize_point([490, 500]) == [0.49, 0.5]

    s1 = score_visual_evidence(reg, b_unit, [0.49, 0.5])
    s2 = score_visual_evidence(reg, b_thousand, [0.49, 0.5])
    assert s1 == s2
    assert s1["evidence_valid"] is True

    # Trivial full-image bounding box must be rejected even though it overlaps the GT box
    trivial = score_visual_evidence(reg, [0.0, 0.0, 0.98, 0.98], [0.49, 0.5])
    assert trivial["evidence_valid"] is False

    # Missing coordinates must fail cleanly
    missing = score_visual_evidence(reg, None, None)
    assert missing["evidence_valid"] is False


def test_all_generators_emit_evidence_regions_and_metrics(tmp_path: Path) -> None:
    families = [
        build_topology_family(0, st, 42 + i, tmp_path / "topo") for i, st in enumerate(TOPOLOGY_SUBTASKS)
    ] + [
        build_chart_family(0, st, 82 + i, tmp_path / "charts") for i, st in enumerate(CHART_SUBTASKS)
    ]
    tasks = [t for fam in families for t in (fam.baseline, fam.meaningful, fam.nuisance)]
    for t in tasks:
        reg = t.metadata.get("evidence_region")
        assert isinstance(reg, dict)
        box = reg.get("bbox")
        assert isinstance(box, list) and len(box) == 4
        assert 0.0 <= box[0] < box[2] <= 1.0
        assert 0.0 <= box[1] < box[3] <= 1.0

    client_prior = build_vlm_client("sim-prior-heavy")
    client_hi = build_vlm_client("sim-high-res")
    recs = [evaluate_evidence_task(client_prior, t) for t in tasks] + [
        evaluate_evidence_task(client_hi, t) for t in tasks
    ]

    sum_prior = summarize_evidence_records(recs, "sim-prior-heavy")
    sum_hi = summarize_evidence_records(recs, "sim-high-res")
    assert sum_hi.evs > sum_prior.evs
    assert sum_hi.eas >= sum_prior.eas
    assert sum_prior.ece is not None and 0.0 <= sum_prior.ece <= 1.0
    assert sum_prior.confidence_label == "self_reported_confidence"


def test_perceptual_near_duplicate_check_in_validate_family(tmp_path: Path) -> None:
    fam = build_topology_family(0, "gap_vs_connected", 101, tmp_path)
    # Overwrite meaningful image with a nearly identical image differing by a single pixel
    with Image.open(fam.baseline.image_path) as im:
        clone = im.copy()
    clone.putpixel((0, 0), (1, 2, 3))
    clone.save(fam.meaningful.image_path)

    # Recompute SHA-256 so SHA-256 differs, triggering perceptual near-duplicate check
    from blindspot_hunter.generators.topology import _sha256_file

    fam.meaningful.image_sha256 = _sha256_file(Path(fam.meaningful.image_path))
    _, changed = perceptual_image_diff(fam.baseline.image_path, fam.meaningful.image_path)
    assert changed == 1

    ok, notes = validate_family(fam)
    assert ok is False
    assert any("perceptually near-identical" in n for n in notes)


def test_api_eval_evidence_endpoint() -> None:
    client = TestClient(app)
    r = client.post(
        "/api/eval-evidence",
        json={
            "domain": "charts",
            "subtask": "truncated_axis",
            "seed": 101,
            "model_id": "sim-prior-heavy",
            "params": {"is_double_or_more": False, "y_min": 72},
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert "evidence_records" in body and "summary" in body
    assert body["evidence_records"]["baseline"]["gt_bbox"] is not None


def test_four_way_diagnostic_mechanism_classification() -> None:
    assert classify_diagnostic_mechanism(is_correct=True, evidence_valid=True) == "grounded_perception"
    assert classify_diagnostic_mechanism(is_correct=True, evidence_valid=False) == "ungrounded_correct_guess"
    assert classify_diagnostic_mechanism(is_correct=False, evidence_valid=True) == "reasoning_failure"
    assert classify_diagnostic_mechanism(is_correct=False, evidence_valid=False) == "visual_perception_failure"
    assert classify_diagnostic_mechanism(is_correct=False, evidence_valid=False, parse_failed=True) == "instruction_following_failure"
    assert (
        classify_diagnostic_mechanism(
            is_correct=False,
            evidence_valid=False,
            is_nuisance=True,
            baseline_correct=True,
            baseline_evidence_valid=True,
        )
        == "nuisance_sensitivity"
    )
