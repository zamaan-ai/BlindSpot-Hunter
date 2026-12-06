"""Visual Evidence Verification Engine (EVS/EAS) & Self-Reported Confidence Calibration (ECE/Abstention)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from blindspot_hunter.cache import ResponseCache
from blindspot_hunter.metrics import wilson_ci95
from blindspot_hunter.models import BaseVLMClient, normalize_choice_answer
from blindspot_hunter.schemas import ConditionRole, Domain, TaskSpec

EVIDENCE_CACHE_PREFIX = "evidence_v1::"


class EvidenceProbeRecord(BaseModel):
    """Structured answer + observable visual evidence + self-reported confidence for one task."""

    task_id: str
    family_id: str
    model_id: str
    is_simulated: bool = False
    condition: ConditionRole
    domain: Domain
    subtask: str
    ground_truth: str
    parsed_answer: str
    is_correct: bool
    abstained: bool = False
    self_reported_confidence: float | None = None
    confidence_label: str = "self_reported_confidence"
    cited_bbox: list[float] | None = None
    cited_point: list[float] | None = None
    cited_evidence_type: str = ""
    visual_observation: str = ""
    gt_bbox: list[float] | None = None
    gt_alt_bboxes: list[list[float]] = Field(default_factory=list)
    gt_evidence_type: str = ""
    evidence_valid: bool = False
    evidence_iou: float = 0.0
    evidence_containment: float = 0.0
    point_in_region: bool = False
    center_distance: float | None = None
    evidence_answer_agreement: bool = False
    right_answer_wrong_evidence: bool = False
    diagnostic_class: str = "grounded_perception"
    validation_note: str = ""
    raw_response: str = ""
    latency_ms: float = 0.0
    cached: bool = False
    error: str | None = None


class EvidenceSummary(BaseModel):
    """Aggregated Visual Evidence Verification & Self-Reported Confidence report."""

    model_id: str
    is_simulated: bool = False
    confidence_label: str = "self_reported_confidence"
    n_tasks: int
    n_answered: int
    n_abstained: int
    coverage: float
    selective_risk: float
    answer_accuracy: float
    evs: float  # Evidence Validity Score among answered tasks
    eas: float  # Evidence-Answer Agreement Score (correct & evidence_valid)
    right_answer_wrong_evidence_count: int
    right_answer_wrong_evidence_rate: float
    brier_score: float | None = None
    ece: float | None = None
    accuracy_ci95: tuple[float, float]
    evs_ci95: tuple[float, float]
    eas_ci95: tuple[float, float]
    diagnostic_breakdown: dict[str, int] = Field(default_factory=dict)
    calibration_bins: list[dict[str, Any]] = Field(default_factory=list)


def build_evidence_prompt(task: TaskSpec) -> str:
    """Build deterministic structured JSON prompt requesting answer, visual coordinates, and confidence."""
    choices_str = ", ".join(task.answer_choices)
    return (
        f"Question: {task.question}\n"
        f"Allowed answer choices: [{choices_str}].\n\n"
        "Respond strictly with ONE valid JSON object (no markdown fences, no extra prose) matching this exact schema:\n"
        "{\n"
        f'  "answer": "<one of {choices_str}, or ABSTAIN if image is unreadable>",\n'
        '  "abstain": false,\n'
        '  "self_reported_confidence": 0.0,\n'
        '  "evidence_type": "<short feature tag: e.g. bridge_gap, intersection, ring_opening, target_bar, y_axis_scale>",\n'
        '  "evidence_bbox": [x1, y1, x2, y2],\n'
        '  "evidence_point": [x, y],\n'
        '  "observation": "<one short sentence describing the decisive visual feature>"\n'
        "}\n"
        "Coordinate rules: use normalized top-left origin coordinates in [0.0, 1.0] "
        "(0,0 is top-left corner, 1,1 is bottom-right corner), with x1 < x2 and y1 < y2 tightly framing "
        "ONLY the decisive visual feature (not the entire image)."
    )


def _scale_pair(vals: list[float]) -> list[float] | None:
    if any(not math.isfinite(v) or v < -0.02 for v in vals):
        return None
    mx = max(vals)
    if mx > 1.05:
        if mx <= 1000.5:
            vals = [v / 1000.0 for v in vals]
        else:
            return None
    return [round(max(0.0, min(1.0, v)), 4) for v in vals]


def normalize_bbox(raw: Any) -> list[float] | None:
    """Normalize [x1, y1, x2, y2] supporting both [0, 1] and [0, 1000] scales; reject invalid boxes."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        nums = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    scaled = _scale_pair(nums)
    if scaled is None:
        return None
    x1, y1, x2, y2 = scaled
    if x2 <= x1 or y2 <= y1:
        return None
    if (x2 - x1) < 0.005 or (y2 - y1) < 0.005:
        return None
    return [x1, y1, x2, y2]


def normalize_point(raw: Any) -> list[float] | None:
    """Normalize [x, y] supporting both [0, 1] and [0, 1000] scales."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        nums = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    return _scale_pair(nums)


def _extract_json_dict(raw_response: str) -> dict[str, Any] | None:
    cleaned = raw_response.strip()
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def _box_metrics(box_a: list[float], box_b: list[float]) -> tuple[float, float]:
    """Return (IoU, intersection / min_area) between two [x1, y1, x2, y2] boxes."""
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max((box_a[2] - box_a[0]) * (box_a[3] - box_a[1]), 1e-9)
    area_b = max((box_b[2] - box_b[0]) * (box_b[3] - box_b[1]), 1e-9)
    union = max(area_a + area_b - inter, 1e-9)
    return inter / union, inter / min(area_a, area_b)


def score_visual_evidence(
    evidence_region: dict[str, Any] | None,
    cited_bbox: list[float] | None,
    cited_point: list[float] | None,
    abstained: bool = False,
) -> dict[str, Any]:
    """Deterministically validate model-cited coordinates against task ground-truth geometry."""
    if not evidence_region or not evidence_region.get("bbox"):
        return {
            "evidence_valid": False,
            "evidence_iou": 0.0,
            "evidence_containment": 0.0,
            "point_in_region": False,
            "center_distance": None,
            "validation_note": "No deterministic ground-truth evidence region on task.",
        }

    gt_bbox = list(evidence_region["bbox"])
    all_gt_boxes = [gt_bbox] + [list(b) for b in evidence_region.get("alt_bboxes", [])]
    anchor = evidence_region.get("anchor_point") or [
        (gt_bbox[0] + gt_bbox[2]) / 2.0,
        (gt_bbox[1] + gt_bbox[3]) / 2.0,
    ]

    if abstained:
        return {
            "evidence_valid": False,
            "evidence_iou": 0.0,
            "evidence_containment": 0.0,
            "point_in_region": False,
            "center_distance": None,
            "validation_note": "Model abstained.",
        }

    if cited_bbox is None and cited_point is None:
        return {
            "evidence_valid": False,
            "evidence_iou": 0.0,
            "evidence_containment": 0.0,
            "point_in_region": False,
            "center_distance": None,
            "validation_note": "Missing or malformed evidence coordinates.",
        }

    # Reject trivial full-canvas bounding box cheats
    if cited_bbox is not None:
        cited_area = (cited_bbox[2] - cited_bbox[0]) * (cited_bbox[3] - cited_bbox[1])
        if cited_area > 0.72:
            return {
                "evidence_valid": False,
                "evidence_iou": 0.0,
                "evidence_containment": 0.0,
                "point_in_region": False,
                "center_distance": None,
                "validation_note": f"Cited bbox covers {cited_area:.0%} of image (>72% trivial box rejected).",
            }

    best_iou = 0.0
    best_containment = 0.0
    if cited_bbox is not None:
        for gb in all_gt_boxes:
            iou, cont = _box_metrics(cited_bbox, gb)
            best_iou = max(best_iou, iou)
            best_containment = max(best_containment, cont)

    probe_pt = cited_point
    if probe_pt is None and cited_bbox is not None:
        probe_pt = [(cited_bbox[0] + cited_bbox[2]) / 2.0, (cited_bbox[1] + cited_bbox[3]) / 2.0]

    point_in_region = False
    center_dist: float | None = None
    if probe_pt is not None:
        center_dist = round(math.hypot(probe_pt[0] - float(anchor[0]), probe_pt[1] - float(anchor[1])), 4)
        pt_pad = 0.04
        for gb in all_gt_boxes:
            if (gb[0] - pt_pad) <= probe_pt[0] <= (gb[2] + pt_pad) and (gb[1] - pt_pad) <= probe_pt[1] <= (gb[3] + pt_pad):
                point_in_region = True
                break

    valid = bool(best_iou >= 0.05 or best_containment >= 0.25 or point_in_region)
    note = (
        f"Matched ground-truth {evidence_region.get('evidence_type', 'region')} "
        f"(IoU={best_iou:.2f}, containment={best_containment:.2f}, point_hit={point_in_region})."
        if valid
        else f"Cited coordinates missed ground-truth {evidence_region.get('evidence_type', 'region')} "
        f"(IoU={best_iou:.2f}, dist={center_dist})."
    )
    return {
        "evidence_valid": valid,
        "evidence_iou": round(best_iou, 4),
        "evidence_containment": round(best_containment, 4),
        "point_in_region": point_in_region,
        "center_distance": center_dist,
        "validation_note": note,
    }


def _simulate_evidence_response(client: BaseVLMClient, task: TaskSpec) -> str:
    """Deterministic simulated JSON evidence response for offline testing & CI."""
    p_fn = getattr(client, "_success_probability", None)
    p = float(p_fn(task)) if callable(p_fn) else 0.85
    is_prior_heavy = client.model_id == "sim-prior-heavy"

    digest = hashlib.sha256(f"ev:{task.task_id}:{client.model_id}:{task.seed}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little") % (2**31))

    correct = float(rng.random()) <= p
    if correct:
        ans = task.ground_truth
    else:
        wrong = [c for c in task.answer_choices if c != task.ground_truth]
        ans = str(rng.choice(wrong))

    # sim-prior-heavy frequently exhibits Demo C (correct answer, wrong region + overconfident)
    ev_reg = task.metadata.get("evidence_region", {})
    gt_box = ev_reg.get("bbox") or [0.4, 0.4, 0.6, 0.6]
    anchor = ev_reg.get("anchor_point") or [(gt_box[0] + gt_box[2]) / 2.0, (gt_box[1] + gt_box[3]) / 2.0]

    abstain = bool(is_prior_heavy and p < 0.22 and float(rng.random()) < 0.35)
    loc_hit = float(rng.random()) <= (0.55 if is_prior_heavy else 0.92)
    if loc_hit and not abstain:
        jx = float(rng.uniform(-0.025, 0.025))
        jy = float(rng.uniform(-0.025, 0.025))
        cited_bbox = [
            round(max(0.0, gt_box[0] + jx), 4),
            round(max(0.0, gt_box[1] + jy), 4),
            round(min(1.0, gt_box[2] + jx), 4),
            round(min(1.0, gt_box[3] + jy), 4),
        ]
        cited_point = [round(max(0.0, min(1.0, anchor[0] + jx)), 4), round(max(0.0, min(1.0, anchor[1] + jy)), 4)]
    else:
        # Wrong distraction corner
        cited_bbox = [0.76, 0.05, 0.94, 0.22]
        cited_point = [0.85, 0.13]

    conf = min(0.99, max(0.05, (0.88 if is_prior_heavy else p) + float(rng.uniform(-0.08, 0.08))))
    payload = {
        "answer": "ABSTAIN" if abstain else ans,
        "abstain": abstain,
        "self_reported_confidence": round(conf, 3),
        "evidence_type": ev_reg.get("evidence_type", "simulated_feature"),
        "evidence_bbox": cited_bbox,
        "evidence_point": cited_point,
        "observation": f"Simulated inspection focused near {cited_point} (is_simulated=True).",
    }
    return json.dumps(payload)


def evaluate_evidence_task(
    client: BaseVLMClient,
    task: TaskSpec,
    cache: ResponseCache | None = None,
    temperature: float = 0.0,
) -> EvidenceProbeRecord:
    """Query a VLM for answer + visual evidence + self-reported confidence and verify deterministically."""
    t0 = time.perf_counter()
    prompt = build_evidence_prompt(task)
    cache_q = f"{EVIDENCE_CACHE_PREFIX}{prompt}"
    cached = False
    error: str | None = None
    raw = ""

    if client.is_simulated:
        raw = _simulate_evidence_response(client, task)
    else:
        if cache is not None:
            hit = cache.get(task.image_sha256, cache_q, client.model_id, temperature)
            if hit is not None:
                raw = hit
                cached = True
        if not cached:
            try:
                raw = client.query_image(
                    task,
                    temperature=temperature,
                    prompt_override=prompt,
                    json_mode=True,
                    max_tokens=512,
                )
                if cache is not None and raw.strip():
                    cache.set(task.image_sha256, cache_q, client.model_id, temperature, raw)
            except Exception as exc:  # noqa: BLE001
                error = str(exc)
                raw = ""

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    obj = _extract_json_dict(raw) if not error else None

    abstained = False
    conf: float | None = None
    cited_bbox: list[float] | None = None
    cited_point: list[float] | None = None
    cited_type = ""
    observation = ""
    parsed_ans = "PARSE_ERROR"

    if obj is not None:
        raw_ans = str(obj.get("answer", "")).strip()
        abstained = bool(obj.get("abstain", False)) or raw_ans.upper() == "ABSTAIN"
        parsed_ans = "ABSTAIN" if abstained else normalize_choice_answer(raw_ans, task.answer_choices)
        try:
            raw_c = obj.get("self_reported_confidence", obj.get("confidence"))
            if raw_c is not None:
                c_val = float(raw_c)
                if c_val > 1.0 and c_val <= 100.0:
                    c_val /= 100.0
                conf = round(max(0.0, min(1.0, c_val)), 4)
        except (TypeError, ValueError):
            conf = None
        cited_bbox = normalize_bbox(obj.get("evidence_bbox"))
        cited_point = normalize_point(obj.get("evidence_point"))
        cited_type = str(obj.get("evidence_type", ""))[:80]
        observation = str(obj.get("observation", ""))[:240]
    elif raw.strip() and not error:
        parsed_ans = normalize_choice_answer(raw, task.answer_choices)

    is_correct = (not abstained) and (parsed_ans == task.ground_truth)
    ev_reg = task.metadata.get("evidence_region")
    scored = score_visual_evidence(ev_reg, cited_bbox, cited_point, abstained=abstained)
    ev_valid = bool(scored["evidence_valid"])
    eas = bool(is_correct and ev_valid)
    demo_c = bool(is_correct and not ev_valid)
    diag = classify_diagnostic_mechanism(
        is_correct=is_correct,
        evidence_valid=ev_valid,
        abstained=abstained,
        parse_failed=(parsed_ans == "PARSE_ERROR" or bool(error)),
    )

    return EvidenceProbeRecord(
        task_id=task.task_id,
        family_id=task.family_id,
        model_id=client.model_id,
        is_simulated=client.is_simulated,
        condition=task.condition,
        domain=task.domain,
        subtask=task.subtask,
        ground_truth=task.ground_truth,
        parsed_answer=parsed_ans,
        is_correct=is_correct,
        abstained=abstained,
        self_reported_confidence=conf,
        cited_bbox=cited_bbox,
        cited_point=cited_point,
        cited_evidence_type=cited_type,
        visual_observation=observation,
        gt_bbox=ev_reg.get("bbox") if isinstance(ev_reg, dict) else None,
        gt_alt_bboxes=ev_reg.get("alt_bboxes", []) if isinstance(ev_reg, dict) else [],
        gt_evidence_type=ev_reg.get("evidence_type", "") if isinstance(ev_reg, dict) else "",
        evidence_valid=ev_valid,
        evidence_iou=scored["evidence_iou"],
        evidence_containment=scored["evidence_containment"],
        point_in_region=scored["point_in_region"],
        center_distance=scored["center_distance"],
        evidence_answer_agreement=eas,
        right_answer_wrong_evidence=demo_c,
        diagnostic_class=diag,
        validation_note=scored["validation_note"],
        raw_response=raw[:600],
        latency_ms=latency_ms,
        cached=cached,
        error=error,
    )


def classify_diagnostic_mechanism(
    is_correct: bool,
    evidence_valid: bool,
    abstained: bool = False,
    parse_failed: bool = False,
    is_nuisance: bool = False,
    baseline_correct: bool | None = None,
    baseline_evidence_valid: bool | None = None,
) -> str:
    """Separate Perception, Reasoning, Nuisance Sensitivity, Instruction Following, and Demo C guesses."""
    if parse_failed:
        return "instruction_following_failure"
    if abstained:
        return "abstained"
    if is_nuisance and baseline_correct:
        if (not is_correct) or (baseline_evidence_valid and not evidence_valid):
            return "nuisance_sensitivity"
    if not is_correct:
        return "reasoning_failure" if evidence_valid else "visual_perception_failure"
    return "grounded_perception" if evidence_valid else "ungrounded_correct_guess"


def summarize_evidence_records(records: list[EvidenceProbeRecord], model_id: str) -> EvidenceSummary:
    """Compute EVS, EAS, Demo C, 4-way diagnostic breakdown, Coverage, Selective Risk, Brier, and ECE."""
    rows = [r for r in records if r.model_id == model_id]
    n = len(rows)
    if n == 0:
        return EvidenceSummary(
            model_id=model_id,
            is_simulated=False,
            n_tasks=0,
            n_answered=0,
            n_abstained=0,
            coverage=0.0,
            selective_risk=0.0,
            answer_accuracy=0.0,
            evs=0.0,
            eas=0.0,
            right_answer_wrong_evidence_count=0,
            right_answer_wrong_evidence_rate=0.0,
            accuracy_ci95=(0.0, 0.0),
            evs_ci95=(0.0, 0.0),
            eas_ci95=(0.0, 0.0),
        )

    baseline_by_fam = {
        r.family_id: r for r in rows if r.condition == ConditionRole.BASELINE
    }
    diag_counts: dict[str, int] = {
        "grounded_perception": 0,
        "visual_perception_failure": 0,
        "reasoning_failure": 0,
        "nuisance_sensitivity": 0,
        "instruction_following_failure": 0,
        "ungrounded_correct_guess": 0,
    }
    for r in rows:
        base_r = baseline_by_fam.get(r.family_id)
        d_cls = classify_diagnostic_mechanism(
            is_correct=r.is_correct,
            evidence_valid=r.evidence_valid,
            abstained=r.abstained,
            parse_failed=(r.parsed_answer == "PARSE_ERROR" or bool(r.error)),
            is_nuisance=(r.condition == ConditionRole.NUISANCE),
            baseline_correct=base_r.is_correct if base_r else None,
            baseline_evidence_valid=base_r.evidence_valid if base_r else None,
        )
        r.diagnostic_class = d_cls
        diag_counts[d_cls] = diag_counts.get(d_cls, 0) + 1

    is_sim = any(r.is_simulated for r in rows)
    answered = [r for r in rows if not r.abstained]
    n_ans = len(answered)
    n_abs = n - n_ans

    n_correct = sum(1 for r in answered if r.is_correct)
    n_ev_valid = sum(1 for r in answered if r.evidence_valid)
    n_eas = sum(1 for r in rows if r.evidence_answer_agreement)
    n_demo_c = sum(1 for r in rows if r.right_answer_wrong_evidence)

    # Confidence calibration (only on answered tasks with finite self-reported confidence)
    conf_rows = [r for r in answered if r.self_reported_confidence is not None]
    brier: float | None = None
    ece: float | None = None
    bins_out: list[dict[str, Any]] = []
    if conf_rows:
        brier = round(
            sum((float(r.self_reported_confidence) - (1.0 if r.is_correct else 0.0)) ** 2 for r in conf_rows)
            / len(conf_rows),
            4,
        )
        ece_acc = 0.0
        for b_idx in range(5):
            lo, hi = b_idx * 0.2, (b_idx + 1) * 0.2
            in_bin = [
                r
                for r in conf_rows
                if (lo <= float(r.self_reported_confidence) < hi)
                or (b_idx == 4 and abs(float(r.self_reported_confidence) - 1.0) < 1e-6)
            ]
            if not in_bin:
                bins_out.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": 0, "avg_confidence": None, "accuracy": None})
                continue
            avg_c = sum(float(r.self_reported_confidence) for r in in_bin) / len(in_bin)
            acc_b = sum(1.0 for r in in_bin if r.is_correct) / len(in_bin)
            ece_acc += (len(in_bin) / len(conf_rows)) * abs(acc_b - avg_c)
            bins_out.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": len(in_bin),
                    "avg_confidence": round(avg_c, 4),
                    "accuracy": round(acc_b, 4),
                }
            )
        ece = round(ece_acc, 4)

    return EvidenceSummary(
        model_id=model_id,
        is_simulated=is_sim,
        n_tasks=n,
        n_answered=n_ans,
        n_abstained=n_abs,
        coverage=round(n_ans / n, 4),
        selective_risk=round((n_ans - n_correct) / max(n_ans, 1), 4),
        answer_accuracy=round(n_correct / n, 4),
        evs=round(n_ev_valid / max(n_ans, 1), 4),
        eas=round(n_eas / n, 4),
        right_answer_wrong_evidence_count=n_demo_c,
        right_answer_wrong_evidence_rate=round(n_demo_c / n, 4),
        brier_score=brier,
        ece=ece,
        accuracy_ci95=wilson_ci95(n_correct, n),
        evs_ci95=wilson_ci95(n_ev_valid, max(n_ans, 1)),
        eas_ci95=wilson_ci95(n_eas, n),
        diagnostic_breakdown=diag_counts,
        calibration_bins=bins_out,
    )
