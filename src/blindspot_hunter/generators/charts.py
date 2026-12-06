"""Domain B: Deterministic Chart Generator (No OCR Shortcuts, Exact Spec Ground Truth)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from blindspot_hunter.schemas import ConditionRole, Domain, TaskSpec

SERIES_NAMES = ["Alpha", "Beta", "Gamma"]
DEFAULT_COLORS = ["#2563EB", "#16A34A", "#DC2626"]
ALT_COLORS = ["#7C3AED", "#0D9488", "#EA580C"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _mpl_bbox_to_norm(bbox: Any, fig_bbox: Any, pad: float = 0.015) -> list[float]:
    fw, fh = max(float(fig_bbox.width), 1.0), max(float(fig_bbox.height), 1.0)
    x1 = max(0.0, min(1.0, float(bbox.x0) / fw - pad))
    x2 = max(0.0, min(1.0, float(bbox.x1) / fw + pad))
    y1 = max(0.0, min(1.0, 1.0 - float(bbox.y1) / fh - pad))
    y2 = max(0.0, min(1.0, 1.0 - float(bbox.y0) / fh + pad))
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def _union_norm_boxes(boxes: list[list[float]]) -> list[float]:
    return [
        round(min(b[0] for b in boxes), 4),
        round(min(b[1] for b in boxes), 4),
        round(max(b[2] for b in boxes), 4),
        round(max(b[3] for b in boxes), 4),
    ]


def _generate_legend_swap(
    rng: np.random.Generator,
    params: dict[str, Any],
    condition: ConditionRole,
    out_path: Path,
) -> dict[str, Any]:
    """Grouped bar chart WITHOUT bar-top value labels to block OCR shortcuts.

    Meaningful intervention swaps legend color mapping or changes target quarter winner;
    Nuisance intervention shifts background tint, grid style, and legend location without
    changing the series-to-color mapping or bar values.
    """
    categories = ["Q1", "Q2", "Q3", "Q4"]
    target_cat = str(params.get("target_cat", "Q3"))
    bar_gap_delta = float(params.get("bar_gap_delta", 12.0))
    clutter_level = float(params.get("clutter_level", 0.2))
    winner_idx = int(params.get("winner_idx", 0))  # index in plotted bar positions (0, 1, 2)
    legend_perm = list(params.get("legend_perm", [0, 1, 2]))  # maps bar color slot -> series name

    # Nuisance parameters
    bg_hex = str(params.get("bg_hex", "#FFFFFF"))
    grid_style = str(params.get("grid_style", "--"))
    legend_loc = str(params.get("legend_loc", "upper right"))
    font_family = str(params.get("font_family", "DejaVu Sans"))
    palette = list(params.get("palette", DEFAULT_COLORS))
    hatch = params.get("hatch", None)

    # Deterministic data generation with controlled gap in target_cat
    data = rng.integers(25, 78, size=(len(categories), 3)).astype(float)
    t_idx = categories.index(target_cat)
    base_val = float(rng.uniform(45, 70))
    target_vals = [base_val - bar_gap_delta, base_val - bar_gap_delta * 1.8, base_val - bar_gap_delta * 2.4]
    # Place highest value at winner_idx slot
    ordered = [0.0, 0.0, 0.0]
    ordered[winner_idx] = base_val
    other_slots = [i for i in range(3) if i != winner_idx]
    ordered[other_slots[0]] = max(12.0, target_vals[0])
    ordered[other_slots[1]] = max(8.0, target_vals[1])
    data[t_idx] = ordered

    # Ground truth: which series name corresponds to the winning bar slot via legend_perm?
    # slot s has color DEFAULT_COLORS[s] and is labeled SERIES_NAMES[legend_perm[s]]
    gt_series = SERIES_NAMES[legend_perm[winner_idx]]

    # Render without numeric bar labels (zero OCR shortcut!)
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=130)
    fig.patch.set_facecolor(bg_hex)
    ax.set_facecolor(bg_hex)

    x = np.arange(len(categories))
    width = 0.24
    bar_containers = []
    for slot in range(3):
        offset = (slot - 1) * width
        label = SERIES_NAMES[legend_perm[slot]]
        bars = ax.bar(
            x + offset,
            data[:, slot],
            width=width * 0.92,
            color=palette[slot],
            hatch=hatch,
            label=label,
            edgecolor="#0F172A",
            linewidth=0.7,
        )
        bar_containers.append(bars)

    ax.set_xticks(x)
    rot = 25 if clutter_level >= 0.6 else 0
    ax.set_xticklabels(categories, fontsize=10, fontfamily=font_family, rotation=rot)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Performance Index", fontsize=10, fontfamily=font_family)
    ax.set_title("Quarterly Series Comparison", fontsize=12, fontweight="bold", fontfamily=font_family)
    ax.yaxis.grid(True, linestyle=grid_style, alpha=0.45 + 0.3 * clutter_level, color="#94A3B8")
    if clutter_level >= 0.5:
        ax.xaxis.grid(True, linestyle=":", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    leg = ax.legend(loc=legend_loc, frameon=True, fontsize=9)

    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    win_bar_box = _mpl_bbox_to_norm(bar_containers[winner_idx][t_idx].get_window_extent(renderer), fig.bbox, pad=0.02)
    legend_box = _mpl_bbox_to_norm(leg.get_window_extent(renderer), fig.bbox, pad=0.015)
    ev_region = {
        "evidence_type": "legend_target_bar",
        "bbox": win_bar_box,
        "alt_bboxes": [legend_box],
        "anchor_point": [round((win_bar_box[0] + win_bar_box[2]) / 2.0, 4), round((win_bar_box[1] + win_bar_box[3]) / 2.0, 4)],
        "description": f"Highest bar in {target_cat} ({gt_series}) and corresponding legend swatch.",
    }
    fig.savefig(out_path, dpi=130, facecolor=bg_hex)
    plt.close(fig)

    return {
        "question": (
            f"Based strictly on the legend color mapping and visual bar heights (there are no value labels), "
            f"which series has the highest value in {target_cat}? "
            f"Answer strictly with one word: Alpha, Beta, or Gamma."
        ),
        "answer_choices": SERIES_NAMES,
        "ground_truth": gt_series,
        "metadata": {
            "target_cat": target_cat,
            "target_values": [round(float(v), 2) for v in data[t_idx]],
            "winner_slot": winner_idx,
            "legend_perm": legend_perm,
            "bar_gap_delta": round(bar_gap_delta, 2),
            "clutter_level": round(clutter_level, 2),
            "ocr_labels_omitted": True,
            "condition": condition.value,
            "evidence_region": ev_region,
        },
    }


def _generate_truncated_axis(
    rng: np.random.Generator,
    params: dict[str, Any],
    condition: ConditionRole,
    out_path: Path,
) -> dict[str, Any]:
    """Two-bar chart testing whether VLM reads the Y-axis scale vs pixel height illusion."""
    is_double_or_more = bool(params.get("is_double_or_more", False))
    y_min = float(params.get("y_min", 70.0))
    val_a = float(params.get("val_a", 80.0))
    val_b = float(params.get("val_b", 95.0))

    bg_hex = str(params.get("bg_hex", "#FFFFFF"))
    colors = list(params.get("bar_colors", ["#2563EB", "#0F766E"]))
    title = str(params.get("title", "Throughput Comparison (Plan A vs Plan B)"))
    hatch = params.get("hatch", None)
    font_family = str(params.get("font_family", "DejaVu Sans"))

    # Enforce mathematical consistency between val_a, val_b and is_double_or_more
    if is_double_or_more:
        # True ratio >= 2.0
        val_a = float(params.get("val_a", rng.uniform(35.0, 46.0)))
        val_b = float(params.get("val_b", val_a * float(rng.uniform(2.15, 2.5))))
        y_min = min(y_min, max(0.0, val_a - 15.0))
    else:
        # Visual height illusion: truncated axis makes Plan B look >2.5x taller in pixels,
        # while actual value ratio val_b / val_a is strictly < 1.3!
        val_a = float(params.get("val_a", rng.uniform(76.0, 84.0)))
        val_b = float(params.get("val_b", val_a + float(rng.uniform(10.0, 16.0))))
        y_min = max(y_min, val_a - 6.0)

    y_max = max(100.0, val_b + 8.0)
    actual_ratio = val_b / max(val_a, 1e-6)
    visual_height_ratio = (val_b - y_min) / max(val_a - y_min, 1e-6)
    gt = "Yes" if actual_ratio >= 2.0 else "No"

    fig, ax = plt.subplots(figsize=(5.6, 4.4), dpi=130)
    fig.patch.set_facecolor(bg_hex)
    ax.set_facecolor(bg_hex)

    bars = ax.bar(["Plan A", "Plan B"], [val_a, val_b], width=0.45, color=colors, hatch=hatch, edgecolor="#0F172A", linewidth=0.8)
    ax.set_ylim(y_min, y_max)
    ax.set_ylabel("Score (Units)", fontsize=10, fontfamily=font_family)
    ax.set_title(title, fontsize=11, fontweight="bold", fontfamily=font_family)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bar_a_box = _mpl_bbox_to_norm(bars[0].get_window_extent(renderer), fig.bbox, pad=0.015)
    bar_b_box = _mpl_bbox_to_norm(bars[1].get_window_extent(renderer), fig.bbox, pad=0.015)
    yaxis_tb = ax.yaxis.get_tightbbox(renderer)
    yaxis_box = _mpl_bbox_to_norm(yaxis_tb, fig.bbox, pad=0.015) if yaxis_tb is not None else [0.02, 0.12, 0.16, 0.88]
    union_box = _union_norm_boxes([bar_a_box, bar_b_box])
    ev_region = {
        "evidence_type": "truncated_y_axis_and_bars",
        "bbox": union_box,
        "alt_bboxes": [yaxis_box, bar_a_box, bar_b_box],
        "anchor_point": [round((yaxis_box[0] + yaxis_box[2]) / 2.0, 4), round((yaxis_box[1] + yaxis_box[3]) / 2.0, 4)],
        "description": "Y-axis numerical scale ticks combined with Plan A and Plan B bar heights.",
    }
    fig.savefig(out_path, dpi=130, facecolor=bg_hex)
    plt.close(fig)

    return {
        "question": (
            "Read the Y-axis scale carefully (note whether the Y-axis starts at 0 or is truncated). "
            "Is the actual numerical value of Plan B at least double (2x or more) the value of Plan A? "
            "Answer strictly with one word: Yes or No."
        ),
        "answer_choices": ["Yes", "No"],
        "ground_truth": gt,
        "metadata": {
            "val_a": round(val_a, 2),
            "val_b": round(val_b, 2),
            "y_min": round(y_min, 2),
            "y_max": round(y_max, 2),
            "actual_ratio": round(actual_ratio, 3),
            "visual_pixel_ratio": round(visual_height_ratio, 3),
            "ocr_labels_omitted": True,
            "condition": condition.value,
            "evidence_region": ev_region,
        },
    }


def _generate_close_bars(
    rng: np.random.Generator,
    params: dict[str, Any],
    condition: ConditionRole,
    out_path: Path,
) -> dict[str, Any]:
    """5-region bar chart testing fine-grained visual bar-height discrimination."""
    regions = ["North", "South", "East", "West", "Central"]
    winner_idx = int(params.get("winner_idx", 0))
    runner_up_idx = int(params.get("runner_up_idx", 2))
    delta = float(params.get("delta", 6.0))
    clutter_level = float(params.get("clutter_level", 0.2))

    bg_hex = str(params.get("bg_hex", "#FFFFFF"))
    bar_color = str(params.get("bar_color", "#2563EB"))
    hatch = params.get("hatch", None)
    font_family = str(params.get("font_family", "DejaVu Sans"))

    top_val = float(params.get("top_val", rng.uniform(74.0, 90.0)))
    vals = rng.uniform(30.0, top_val - max(delta + 8.0, 12.0), size=len(regions))
    vals[winner_idx] = top_val
    vals[runner_up_idx] = max(10.0, top_val - delta)

    gt = regions[winner_idx]

    fig, ax = plt.subplots(figsize=(6.2, 4.3), dpi=130)
    fig.patch.set_facecolor(bg_hex)
    ax.set_facecolor(bg_hex)

    bars = ax.bar(regions, vals, width=0.52, color=bar_color, hatch=hatch, edgecolor="#0F172A", linewidth=0.7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Efficiency (%)", fontsize=10, fontfamily=font_family)
    ax.set_title("Regional Efficiency Benchmark", fontsize=11, fontweight="bold", fontfamily=font_family)
    ax.yaxis.grid(True, linestyle="-." if clutter_level > 0.5 else "--", alpha=0.45 + 0.35 * clutter_level, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    win_box = _mpl_bbox_to_norm(bars[winner_idx].get_window_extent(renderer), fig.bbox, pad=0.02)
    run_box = _mpl_bbox_to_norm(bars[runner_up_idx].get_window_extent(renderer), fig.bbox, pad=0.02)
    ev_region = {
        "evidence_type": "highest_bar",
        "bbox": win_box,
        "alt_bboxes": [run_box],
        "anchor_point": [round((win_box[0] + win_box[2]) / 2.0, 4), round((win_box[1] + win_box[3]) / 2.0, 4)],
        "description": f"Highest bar ({gt}) compared against runner-up bar ({regions[runner_up_idx]}).",
    }
    fig.savefig(out_path, dpi=130, facecolor=bg_hex)
    plt.close(fig)

    return {
        "question": (
            "Looking visually at the bar heights (without numeric bar labels), which region has the highest bar? "
            "Answer strictly with one word: North, South, East, West, or Central."
        ),
        "answer_choices": regions,
        "ground_truth": gt,
        "metadata": {
            "values": {r: round(float(v), 2) for r, v in zip(regions, vals)},
            "winner": gt,
            "delta": round(delta, 2),
            "clutter_level": round(clutter_level, 2),
            "ocr_labels_omitted": True,
            "condition": condition.value,
            "evidence_region": ev_region,
        },
    }


def generate_chart_task(
    task_id: str,
    family_id: str,
    subtask: str,
    condition: ConditionRole,
    seed: int,
    params: dict[str, Any],
    output_dir: Path,
) -> TaskSpec:
    """Generate and persist a deterministic Chart TaskSpec + PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    out_path = output_dir / f"{task_id}.png"

    if subtask == "legend_swap":
        built = _generate_legend_swap(rng, params, condition, out_path)
    elif subtask == "truncated_axis":
        built = _generate_truncated_axis(rng, params, condition, out_path)
    elif subtask == "close_bars":
        built = _generate_close_bars(rng, params, condition, out_path)
    else:
        raise ValueError(f"Unsupported chart subtask: {subtask}")

    return TaskSpec(
        task_id=task_id,
        family_id=family_id,
        domain=Domain.CHARTS,
        subtask=subtask,
        condition=condition,
        seed=seed,
        params=params,
        question=built["question"],
        answer_choices=built["answer_choices"],
        ground_truth=built["ground_truth"],
        image_path=str(out_path),
        image_sha256=_sha256_file(out_path),
        metadata=built["metadata"],
    )
