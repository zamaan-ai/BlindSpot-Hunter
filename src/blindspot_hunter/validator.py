"""Module 3: Independent Ground-Truth and Visual Quality Validator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from blindspot_hunter.schemas import (
    Domain,
    InterventionFamily,
    TaskSpec,
    ValidationReport,
)


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def _channel(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _channel(r) + 0.7152 * _channel(g) + 0.0722 * _channel(b)


def contrast_ratio(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    """Compute WCAG 2.1 contrast ratio between foreground and background RGB colors."""
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def perceptual_image_diff(path_a: str | Path, path_b: str | Path) -> tuple[float, int]:
    """Compute normalized mean RGB L1 difference and count of visibly changed pixels."""
    with Image.open(path_a) as im_a, Image.open(path_b) as im_b:
        arr_a = np.asarray(im_a.convert("RGB"), dtype=np.int16)
        if im_b.size != im_a.size:
            im_b = im_b.resize(im_a.size, Image.Resampling.BILINEAR)
        arr_b = np.asarray(im_b.convert("RGB"), dtype=np.int16)
    diff = np.abs(arr_a - arr_b)
    mean_l1 = float(np.mean(diff) / 255.0)
    changed_pixels = int(np.sum(np.max(diff, axis=2) >= 12))
    return mean_l1, changed_pixels


def validate_task(task: TaskSpec) -> ValidationReport:
    """Validate visual legibility, contrast, non-ambiguity, and ground-truth integrity."""
    checks: dict[str, bool] = {}
    reasons: list[str] = []
    metrics: dict[str, float] = {}

    img_path = Path(task.image_path)
    checks["image_exists"] = img_path.exists() and img_path.stat().st_size > 100
    if not checks["image_exists"]:
        reasons.append("Rendered image file missing or empty")
        return ValidationReport(task_id=task.task_id, passed=False, checks=checks, rejection_reasons=reasons)

    with Image.open(img_path) as im:
        arr = np.asarray(im.convert("RGB"))
    h, w, _ = arr.shape
    pixel_std = float(np.std(arr))
    metrics["width"] = float(w)
    metrics["height"] = float(h)
    metrics["pixel_std"] = round(pixel_std, 2)

    checks["resolution_valid"] = w >= 400 and h >= 400
    if not checks["resolution_valid"]:
        reasons.append(f"Image resolution {w}x{h} below minimum 400x400")

    checks["non_blank_image"] = pixel_std >= 4.0
    if not checks["non_blank_image"]:
        reasons.append(f"Image appears blank or uniform (std={pixel_std:.2f})")

    checks["valid_gt_choice"] = task.ground_truth in task.answer_choices
    if not checks["valid_gt_choice"]:
        reasons.append(f"Ground truth '{task.ground_truth}' not in answer_choices")

    meta = task.metadata

    # Independent post-render pixel inspection of the saved PNG's decisive feature region
    ev_reg = meta.get("evidence_region")
    if isinstance(ev_reg, dict) and ev_reg.get("bbox"):
        boxes_to_check = [ev_reg["bbox"]] + list(ev_reg.get("alt_bboxes", []))
        max_region_std = 0.0
        for bx in boxes_to_check:
            x1 = max(0, min(w - 1, int(bx[0] * w)))
            y1 = max(0, min(h - 1, int(bx[1] * h)))
            x2 = max(x1 + 1, min(w, int(bx[2] * w)))
            y2 = max(y1 + 1, min(h, int(bx[3] * h)))
            crop = arr[y1:y2, x1:x2]
            if crop.size > 0:
                max_region_std = max(max_region_std, float(np.std(crop)))
        metrics["rendered_feature_std"] = round(max_region_std, 2)
        checks["rendered_feature_visible"] = max_region_std >= 3.0
        if not checks["rendered_feature_visible"]:
            reasons.append(f"Rendered feature region appears empty (std={max_region_std:.2f} < 3.0)")

    if task.domain == Domain.TOPOLOGY:
        fg = tuple(meta.get("foreground_rgb", (0, 0, 0)))
        bg = tuple(meta.get("background_rgb", (255, 255, 255)))
        cr = contrast_ratio(fg, bg)
        metrics["wcag_contrast"] = round(cr, 2)
        checks["contrast_ok"] = cr >= 3.0
        if not checks["contrast_ok"]:
            reasons.append(f"Foreground/background contrast {cr:.2f} < 3.0 minimum")

        if task.subtask == "gap_vs_connected":
            intended = bool(meta.get("intended_connected"))
            actual = bool(meta.get("shapely_connected"))
            checks["gt_matches_geometry"] = intended == actual
            if not checks["gt_matches_geometry"]:
                reasons.append("Shapely connectivity disagrees with intended parameter")

            gap_actual = float(meta.get("gap_actual_px", 0.0))
            metrics["gap_actual_px"] = gap_actual
            checks["legible_separation"] = True if actual else gap_actual >= 2.0
            if not checks["legible_separation"]:
                reasons.append(f"Disconnected gap {gap_actual:.2f}px is below 2.0px human-legible floor")

        elif task.subtask == "intersection_vs_nearmiss":
            intended = bool(meta.get("intended_intersect"))
            actual = bool(meta.get("shapely_intersect"))
            checks["gt_matches_geometry"] = intended == actual
            if not checks["gt_matches_geometry"]:
                reasons.append("Shapely intersection disagrees with intended parameter")

            dist = float(meta.get("edge_distance_px", 0.0))
            metrics["edge_distance_px"] = dist
            checks["legible_separation"] = True if actual else dist >= 2.0
            if not checks["legible_separation"]:
                reasons.append(f"Near-miss clearance {dist:.2f}px is below 2.0px human-legible floor")

        elif task.subtask == "enclosure_check":
            intended = bool(meta.get("intended_closed"))
            actual = bool(meta.get("shapely_inside_closed"))
            checks["gt_matches_geometry"] = intended == actual
            if not checks["gt_matches_geometry"]:
                reasons.append("Shapely enclosure disagrees with intended parameter")

            gap_arc = float(meta.get("gap_arc_px", 0.0))
            metrics["gap_arc_px"] = gap_arc
            checks["legible_separation"] = True if actual else gap_arc >= 6.0
            if not checks["legible_separation"]:
                reasons.append(f"Opening gap arc {gap_arc:.2f}px is below 6.0px human-legible floor")

    elif task.domain == Domain.CHARTS:
        checks["no_ocr_shortcut"] = bool(meta.get("ocr_labels_omitted", False))
        if not checks["no_ocr_shortcut"]:
            reasons.append("Chart includes direct bar-value labels enabling OCR shortcut")

        if task.subtask == "legend_swap":
            gap = float(meta.get("bar_gap_delta", 0.0))
            metrics["bar_gap_delta"] = gap
            checks["legible_bar_margin"] = gap >= 3.0
            if not checks["legible_bar_margin"]:
                reasons.append(f"Top-bar separation {gap:.2f} < 3.0 units (visually indistinguishable)")

        elif task.subtask == "close_bars":
            delta = float(meta.get("delta", 0.0))
            metrics["delta"] = delta
            checks["legible_bar_margin"] = delta >= 2.5
            if not checks["legible_bar_margin"]:
                reasons.append(f"Bar height delta {delta:.2f} < 2.5 units (visually ambiguous)")

        elif task.subtask == "truncated_axis":
            ratio = float(meta.get("actual_ratio", 1.0))
            metrics["actual_ratio"] = ratio
            # Avoid knife-edge ratios between 1.85 and 2.15 where axis reading is ambiguous
            checks["non_knife_edge_ratio"] = not (1.85 <= ratio <= 2.15)
            if not checks["non_knife_edge_ratio"]:
                reasons.append(f"Ratio {ratio:.2f}x too close to 2.0x threshold without value labels")

    passed = all(checks.values())
    return ValidationReport(
        task_id=task.task_id,
        passed=passed,
        checks=checks,
        rejection_reasons=reasons,
        metrics=metrics,
    )


def validate_family(family: InterventionFamily) -> tuple[bool, list[str]]:
    """Validate that Baseline (A), Meaningful (B), and Nuisance (C) satisfy causal invariants."""
    notes: list[str] = []
    rep_a = validate_task(family.baseline)
    rep_b = validate_task(family.meaningful)
    rep_c = validate_task(family.nuisance)

    for label, rep in [("Baseline A", rep_a), ("Meaningful B", rep_b), ("Nuisance C", rep_c)]:
        if not rep.passed:
            notes.append(f"{label} failed task validation: {'; '.join(rep.rejection_reasons)}")

    if family.baseline.ground_truth == family.meaningful.ground_truth:
        notes.append("Causal invariant violated: Meaningful intervention B did not change ground truth")

    if family.baseline.ground_truth != family.nuisance.ground_truth:
        notes.append("Causal invariant violated: Nuisance intervention C changed ground truth")

    if family.baseline.image_sha256 == family.meaningful.image_sha256:
        notes.append("Meaningful image is byte-identical to Baseline")
    elif Path(family.baseline.image_path).exists() and Path(family.meaningful.image_path).exists():
        _, changed_ab = perceptual_image_diff(family.baseline.image_path, family.meaningful.image_path)
        if changed_ab < 8:
            notes.append(f"Meaningful image is perceptually near-identical to Baseline ({changed_ab} changed px < 8)")
        else:
            ev_a = family.baseline.metadata.get("evidence_region")
            if isinstance(ev_a, dict) and ev_a.get("bbox"):
                with Image.open(family.baseline.image_path) as im_a, Image.open(family.meaningful.image_path) as im_b:
                    arr_a = np.asarray(im_a.convert("RGB"), dtype=np.int16)
                    if im_b.size != im_a.size:
                        im_b = im_b.resize(im_a.size, Image.Resampling.BILINEAR)
                    arr_b = np.asarray(im_b.convert("RGB"), dtype=np.int16)
                h_a, w_a, _ = arr_a.shape
                boxes = [ev_a["bbox"]] + list(ev_a.get("alt_bboxes", []))
                ev_b = family.meaningful.metadata.get("evidence_region")
                if isinstance(ev_b, dict) and ev_b.get("bbox"):
                    boxes.extend([ev_b["bbox"]] + list(ev_b.get("alt_bboxes", [])))
                local_changed = 0
                for bx in boxes:
                    x1 = max(0, min(w_a - 1, int(bx[0] * w_a)))
                    y1 = max(0, min(h_a - 1, int(bx[1] * h_a)))
                    x2 = max(x1 + 1, min(w_a, int(bx[2] * w_a)))
                    y2 = max(y1 + 1, min(h_a, int(bx[3] * h_a)))
                    diff_crop = np.abs(arr_a[y1:y2, x1:x2] - arr_b[y1:y2, x1:x2])
                    local_changed = max(local_changed, int(np.sum(np.max(diff_crop, axis=2) >= 12)))
                if local_changed < 6:
                    notes.append(
                        f"Meaningful edit did not visibly alter pixels inside decisive feature region ({local_changed} px < 6)"
                    )

    if family.baseline.image_sha256 == family.nuisance.image_sha256:
        notes.append("Nuisance image is byte-identical to Baseline")
    elif Path(family.baseline.image_path).exists() and Path(family.nuisance.image_path).exists():
        _, changed_ac = perceptual_image_diff(family.baseline.image_path, family.nuisance.image_path)
        if changed_ac < 8:
            notes.append(f"Nuisance image is perceptually near-identical to Baseline ({changed_ac} changed px < 8)")

    return len(notes) == 0, notes
