"""Module 2: Counterfactual Intervention Engine (Baseline A, Meaningful B, Nuisance C)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from blindspot_hunter.generators.charts import ALT_COLORS, generate_chart_task
from blindspot_hunter.generators.topology import generate_topology_task
from blindspot_hunter.schemas import ConditionRole, Domain, InterventionFamily
from blindspot_hunter.validator import validate_family

TOPOLOGY_SUBTASKS = ["gap_vs_connected", "intersection_vs_nearmiss", "enclosure_check"]
CHART_SUBTASKS = ["legend_swap", "truncated_axis", "close_bars"]

NUISANCE_BG_TINTS_RGB = [(254, 243, 199), (224, 231, 255), (209, 250, 229)]
NUISANCE_BG_HEX = ["#FEF3C7", "#E0E7FF", "#D1FAE5"]


def build_topology_family(
    family_idx: int,
    subtask: str,
    seed: int,
    output_dir: Path,
    override_params: dict[str, Any] | None = None,
) -> InterventionFamily:
    """Create a (Baseline A, Meaningful B, Nuisance C) triplet in Visual Topology."""
    rng = np.random.default_rng(seed)
    family_id = f"topo_{subtask}_{family_idx:03d}"
    img_dir = output_dir / "images" / family_id

    if subtask == "gap_vs_connected":
        base_connected = bool(family_idx % 2 == 0)
        gap_px = float(rng.uniform(4.0, 22.0))
        distractor_count = int(rng.integers(1, 5))
        base_params: dict[str, Any] = {
            "connected": base_connected,
            "gap_px": gap_px,
            "stroke_px": int(rng.choice([8, 10, 12])),
            "distractor_count": distractor_count,
            "offset_y": float(rng.uniform(-25, 25)),
        }
        if override_params:
            base_params.update(override_params)

        meaningful_params = dict(base_params)
        meaningful_params["connected"] = not bool(base_params["connected"])

        nuisance_params = dict(base_params)
        nuisance_params["bg_color"] = NUISANCE_BG_TINTS_RGB[family_idx % len(NUISANCE_BG_TINTS_RGB)]
        nuisance_params["show_grid"] = True
        nuisance_params["grid_color"] = (148, 163, 184)
        nuisance_params["nuisance_frame"] = True
        nuisance_params["corner_badge"] = True
        nuisance_params["distractor_color"] = (100, 116, 139)

    elif subtask == "intersection_vs_nearmiss":
        base_intersect = bool(family_idx % 2 == 0)
        clearance_px = float(rng.uniform(4.0, 20.0))
        base_params = {
            "intersect": base_intersect,
            "clearance_px": clearance_px,
            "stroke_px": 8,
            "distractor_count": int(rng.integers(1, 4)),
            "phase": float(rng.uniform(0.0, 1.2)),
            "amp1": float(rng.uniform(45.0, 68.0)),
        }
        if override_params:
            base_params.update(override_params)

        meaningful_params = dict(base_params)
        meaningful_params["intersect"] = not bool(base_params["intersect"])

        nuisance_params = dict(base_params)
        nuisance_params["bg_color"] = NUISANCE_BG_TINTS_RGB[family_idx % len(NUISANCE_BG_TINTS_RGB)]
        nuisance_params["show_grid"] = True
        nuisance_params["grid_color"] = (148, 163, 184)
        nuisance_params["nuisance_frame"] = True
        nuisance_params["corner_badge"] = True

    elif subtask == "enclosure_check":
        base_closed = bool(family_idx % 2 == 0)
        base_params = {
            "closed": base_closed,
            "gap_deg": float(rng.uniform(16.0, 40.0)),
            "stroke_px": 10,
            "n_sides": int(rng.choice([18, 22, 26])),
            "gap_angle_deg": float(rng.uniform(0.0, 360.0)),
            "dot_dx": float(rng.uniform(-30.0, 30.0)),
            "dot_dy": float(rng.uniform(-30.0, 30.0)),
        }
        if override_params:
            base_params.update(override_params)

        meaningful_params = dict(base_params)
        meaningful_params["closed"] = not bool(base_params["closed"])

        nuisance_params = dict(base_params)
        nuisance_params["bg_color"] = NUISANCE_BG_TINTS_RGB[family_idx % len(NUISANCE_BG_TINTS_RGB)]
        nuisance_params["show_grid"] = True
        nuisance_params["grid_color"] = (148, 163, 184)
        nuisance_params["nuisance_frame"] = True
        nuisance_params["corner_badge"] = True

    else:
        raise ValueError(f"Unknown topology subtask: {subtask}")

    task_a = generate_topology_task(f"{family_id}_A", family_id, subtask, ConditionRole.BASELINE, seed, base_params, img_dir)
    task_b = generate_topology_task(f"{family_id}_B", family_id, subtask, ConditionRole.MEANINGFUL, seed, meaningful_params, img_dir)
    task_c = generate_topology_task(f"{family_id}_C", family_id, subtask, ConditionRole.NUISANCE, seed, nuisance_params, img_dir)

    fam = InterventionFamily(
        family_id=family_id,
        domain=Domain.TOPOLOGY,
        subtask=subtask,
        baseline=task_a,
        meaningful=task_b,
        nuisance=task_c,
    )
    ok, notes = validate_family(fam)
    fam.intervention_valid = ok
    fam.validation_notes = notes
    return fam


def build_chart_family(
    family_idx: int,
    subtask: str,
    seed: int,
    output_dir: Path,
    override_params: dict[str, Any] | None = None,
) -> InterventionFamily:
    """Create a (Baseline A, Meaningful B, Nuisance C) triplet in Chart Understanding."""
    rng = np.random.default_rng(seed)
    family_id = f"chart_{subtask}_{family_idx:03d}"
    img_dir = output_dir / "images" / family_id

    if subtask == "legend_swap":
        target_cat = str(["Q1", "Q2", "Q3", "Q4"][family_idx % 4])
        winner_idx = int(family_idx % 3)
        base_perm = [0, 1, 2]
        # Meaningful swap: rotate legend labels so the winning bar now maps to a different series!
        swapped_perm = [1, 2, 0]
        base_params: dict[str, Any] = {
            "target_cat": target_cat,
            "bar_gap_delta": float(rng.uniform(6.0, 20.0)),
            "clutter_level": float(rng.uniform(0.1, 0.7)),
            "winner_idx": winner_idx,
            "legend_perm": base_perm,
            "bg_hex": "#FFFFFF",
            "grid_style": "--",
            "legend_loc": "upper right",
        }
        if override_params:
            base_params.update(override_params)

        meaningful_params = dict(base_params)
        meaningful_params["legend_perm"] = swapped_perm

        nuisance_params = dict(base_params)
        nuisance_params["bg_hex"] = NUISANCE_BG_HEX[family_idx % len(NUISANCE_BG_HEX)]
        nuisance_params["grid_style"] = ":"
        nuisance_params["legend_loc"] = "upper left"
        nuisance_params["palette"] = ALT_COLORS
        nuisance_params["hatch"] = "//"
        nuisance_params["font_family"] = "DejaVu Serif"

    elif subtask == "truncated_axis":
        base_double = bool(family_idx % 2 == 1)
        base_params = {
            "is_double_or_more": base_double,
            "y_min": 0.0 if base_double else float(rng.uniform(68.0, 74.0)),
            "bg_hex": "#FFFFFF",
            "bar_colors": ["#2563EB", "#0F766E"],
            "title": "Throughput Comparison (Plan A vs Plan B)",
        }
        if override_params:
            base_params.update(override_params)

        meaningful_params = dict(base_params)
        # Remove pinned val_a/val_b so generator samples clean values for flipped ratio
        meaningful_params.pop("val_a", None)
        meaningful_params.pop("val_b", None)
        meaningful_params["is_double_or_more"] = not bool(base_params["is_double_or_more"])
        meaningful_params["y_min"] = 0.0 if meaningful_params["is_double_or_more"] else 70.0

        nuisance_params = dict(base_params)
        nuisance_params["bg_hex"] = NUISANCE_BG_HEX[family_idx % len(NUISANCE_BG_HEX)]
        nuisance_params["bar_colors"] = ["#7C3AED", "#EA580C"]
        nuisance_params["hatch"] = "//"
        nuisance_params["font_family"] = "DejaVu Serif"
        nuisance_params["title"] = "System Throughput: Plan A vs Plan B"

    elif subtask == "close_bars":
        winner_idx = int(family_idx % 5)
        runner_up_idx = (winner_idx + 2) % 5
        base_params = {
            "winner_idx": winner_idx,
            "runner_up_idx": runner_up_idx,
            "delta": float(rng.uniform(4.0, 18.0)),
            "clutter_level": float(rng.uniform(0.1, 0.7)),
            "top_val": float(rng.uniform(76.0, 90.0)),
            "bg_hex": "#FFFFFF",
            "bar_color": "#2563EB",
        }
        if override_params:
            base_params.update(override_params)

        meaningful_params = dict(base_params)
        meaningful_params["winner_idx"] = runner_up_idx
        meaningful_params["runner_up_idx"] = winner_idx

        nuisance_params = dict(base_params)
        nuisance_params["bg_hex"] = NUISANCE_BG_HEX[family_idx % len(NUISANCE_BG_HEX)]
        nuisance_params["bar_color"] = "#0D9488"
        nuisance_params["hatch"] = ".."
        nuisance_params["font_family"] = "DejaVu Serif"

    else:
        raise ValueError(f"Unknown chart subtask: {subtask}")

    task_a = generate_chart_task(f"{family_id}_A", family_id, subtask, ConditionRole.BASELINE, seed, base_params, img_dir)
    task_b = generate_chart_task(f"{family_id}_B", family_id, subtask, ConditionRole.MEANINGFUL, seed, meaningful_params, img_dir)
    task_c = generate_chart_task(f"{family_id}_C", family_id, subtask, ConditionRole.NUISANCE, seed, nuisance_params, img_dir)

    fam = InterventionFamily(
        family_id=family_id,
        domain=Domain.CHARTS,
        subtask=subtask,
        baseline=task_a,
        meaningful=task_b,
        nuisance=task_c,
    )
    ok, notes = validate_family(fam)
    fam.intervention_valid = ok
    fam.validation_notes = notes
    return fam


def generate_dataset(
    output_dir: Path,
    families_per_subtask: int = 3,
    base_seed: int = 42,
    include_stress_rejections: bool = True,
) -> dict[str, Any]:
    """Generate full validated dataset across Topology and Charts + track validator rejections."""
    accepted: list[InterventionFamily] = []
    rejected: list[dict[str, Any]] = []

    idx = 0
    for subtask in TOPOLOGY_SUBTASKS:
        for i in range(families_per_subtask):
            fam = build_topology_family(i, subtask, base_seed + idx * 17, output_dir)
            idx += 1
            if fam.intervention_valid:
                accepted.append(fam)
            else:
                rejected.append({"family_id": fam.family_id, "notes": fam.validation_notes})

    for subtask in CHART_SUBTASKS:
        for i in range(families_per_subtask):
            fam = build_chart_family(i, subtask, base_seed + idx * 17, output_dir)
            idx += 1
            if fam.intervention_valid:
                accepted.append(fam)
            else:
                rejected.append({"family_id": fam.family_id, "notes": fam.validation_notes})

    # Intentional Experiment 1 stress checks proving the Validator catches unanswerable/invalid specs
    if include_stress_rejections:
        bad_gap = build_topology_family(
            991, "gap_vs_connected", base_seed + 991, output_dir,
            override_params={"connected": False, "gap_px": 0.4},
        )
        if not bad_gap.intervention_valid:
            rejected.append({"family_id": bad_gap.family_id, "notes": bad_gap.validation_notes})

        bad_contrast = build_topology_family(
            992, "intersection_vs_nearmiss", base_seed + 992, output_dir,
            override_params={"curve1_color": (248, 250, 252), "bg_color": (255, 255, 255)},
        )
        if not bad_contrast.intervention_valid:
            rejected.append({"family_id": bad_contrast.family_id, "notes": bad_contrast.validation_notes})

        bad_chart = build_chart_family(
            993, "close_bars", base_seed + 993, output_dir,
            override_params={"delta": 0.8},
        )
        if not bad_chart.intervention_valid:
            rejected.append({"family_id": bad_chart.family_id, "notes": bad_chart.validation_notes})

    return {
        "accepted_families": accepted,
        "rejected_candidates": rejected,
        "total_generated": len(accepted) + len(rejected),
        "acceptance_rate": round(len(accepted) / max(len(accepted) + len(rejected), 1), 4),
        "diversity_audit": compute_dataset_diversity(accepted),
    }


def compute_dataset_diversity(families: list[InterventionFamily]) -> dict[str, Any]:
    """Compute quantitative diversity, deduplication, and class-balance metrics."""
    if not families:
        return {"unique_image_ratio": 0.0, "subtask_counts": {}, "ground_truth_balance": {}}

    all_hashes = []
    subtask_counts: dict[str, int] = {}
    gt_counts: dict[str, int] = {}
    for fam in families:
        subtask_counts[fam.subtask] = subtask_counts.get(fam.subtask, 0) + 1
        for task in (fam.baseline, fam.meaningful, fam.nuisance):
            all_hashes.append(task.image_sha256)
            gt_counts[task.ground_truth] = gt_counts.get(task.ground_truth, 0) + 1

    unique_ratio = len(set(all_hashes)) / max(len(all_hashes), 1)
    return {
        "total_tasks": len(all_hashes),
        "unique_images": len(set(all_hashes)),
        "unique_image_ratio": round(unique_ratio, 4),
        "subtask_counts": subtask_counts,
        "ground_truth_balance": gt_counts,
    }
