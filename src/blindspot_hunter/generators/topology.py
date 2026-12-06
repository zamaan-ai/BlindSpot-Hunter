"""Domain A: Deterministic Visual Topology Generator verified via Shapely geometry."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union

from blindspot_hunter.schemas import ConditionRole, Domain, TaskSpec

CANVAS_SIZE = 512


def _norm_bbox(x1: float, y1: float, x2: float, y2: float) -> list[float]:
    return [
        round(max(0.0, min(1.0, x1 / CANVAS_SIZE)), 4),
        round(max(0.0, min(1.0, y1 / CANVAS_SIZE)), 4),
        round(max(0.0, min(1.0, x2 / CANVAS_SIZE)), 4),
        round(max(0.0, min(1.0, y2 / CANVAS_SIZE)), 4),
    ]


def _load_font(size: int = 20) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    import matplotlib

    mpl_font = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")
    for candidate in (
        mpl_font,
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _draw_background(
    draw: ImageDraw.ImageDraw,
    bg_color: tuple[int, int, int],
    grid_color: tuple[int, int, int],
    show_grid: bool,
    corner_badge: bool,
    nuisance_frame: bool = False,
) -> None:
    draw.rectangle([(0, 0), (CANVAS_SIZE, CANVAS_SIZE)], fill=bg_color)
    if show_grid:
        step = 48 if nuisance_frame else 64
        width = 2 if nuisance_frame else 1
        for coord in range(step, CANVAS_SIZE, step):
            draw.line([(coord, 0), (coord, CANVAS_SIZE)], fill=grid_color, width=width)
            draw.line([(0, coord), (CANVAS_SIZE, coord)], fill=grid_color, width=width)
    if nuisance_frame:
        # Distinct dashed-style double border + corner registration stamps (outside geometry zone)
        draw.rectangle([(8, 8), (CANVAS_SIZE - 8, CANVAS_SIZE - 8)], outline=(71, 85, 105), width=3)
        draw.rectangle([(16, 16), (CANVAS_SIZE - 16, CANVAS_SIZE - 16)], outline=(148, 163, 184), width=1)
        badge_font = _load_font(12)
        draw.rectangle([(22, 22), (132, 42)], fill=(30, 41, 59))
        draw.text((28, 25), "VARIANT-C", fill=(254, 243, 199), font=badge_font)
        draw.ellipse([(CANVAS_SIZE - 46, CANVAS_SIZE - 46), (CANVAS_SIZE - 24, CANVAS_SIZE - 24)], outline=(71, 85, 105), width=2)
    elif corner_badge:
        draw.rectangle([(12, 12), (40, 26)], outline=(148, 163, 184), width=2)


def _generate_gap_vs_connected(
    rng: np.random.Generator,
    params: dict[str, Any],
    condition: ConditionRole,
) -> dict[str, Any]:
    """Build two anchors A and B with either a continuous bridge or an exact pixel gap."""
    is_connected = bool(params["connected"])
    gap_px = float(params.get("gap_px", 10.0))
    stroke_px = int(params.get("stroke_px", 10))
    distractor_count = int(params.get("distractor_count", 2))
    offset_y = float(params.get("offset_y", 0.0))

    # Nuisance parameters (visual only, geometry preserved)
    bg_color = tuple(params.get("bg_color", (255, 255, 255)))
    path_color = tuple(params.get("path_color", (29, 78, 216)))
    distractor_color = tuple(params.get("distractor_color", (100, 116, 139)))
    show_grid = bool(params.get("show_grid", False))
    corner_badge = bool(params.get("corner_badge", False))
    nuisance_frame = bool(params.get("nuisance_frame", False))
    grid_color = tuple(params.get("grid_color", (203, 213, 225)))

    center_y = 256.0 + offset_y
    ax, ay = 86.0, center_y + float(rng.uniform(-35, 35))
    bx, by = 426.0, center_y + float(rng.uniform(-35, 35))
    mid_x = 256.0 + float(rng.uniform(-25, 25))
    mid_y = center_y + float(rng.uniform(-45, 45))

    # Build two polygonal/buffered segments so edge-to-edge gap is exact in pixels.
    # Use a horizontal middle bridge around (mid_x, mid_y) so flat caps face cleanly.
    bridge_half_len = 28.0
    left_turn = (mid_x - bridge_half_len, mid_y)
    right_turn = (mid_x + bridge_half_len, mid_y)
    if is_connected:
        line_left = LineString([(ax, ay), left_turn, (mid_x, mid_y)])
        line_right = LineString([(mid_x, mid_y), right_turn, (bx, by)])
        gap_actual_px = 0.0
    else:
        half_gap = gap_px / 2.0
        line_left = LineString([(ax, ay), left_turn, (mid_x - half_gap, mid_y)])
        line_right = LineString([(mid_x + half_gap, mid_y), right_turn, (bx, by)])
        geom_l = line_left.buffer(stroke_px / 2.0, cap_style="flat", join_style="round")
        geom_r = line_right.buffer(stroke_px / 2.0, cap_style="flat", join_style="round")
        gap_actual_px = float(geom_l.distance(geom_r))

    geom_left = line_left.buffer(stroke_px / 2.0, cap_style="flat", join_style="round")
    geom_right = line_right.buffer(stroke_px / 2.0, cap_style="flat", join_style="round")
    anchor_a = Point(ax, ay).buffer(22.0)
    anchor_b = Point(bx, by).buffer(22.0)

    # Generate non-interfering distractor segments kept away from the main path and gap
    distractors: list[LineString] = []
    safe_zone = unary_union([geom_left, geom_right, anchor_a, anchor_b]).buffer(26.0)
    attempts = 0
    while len(distractors) < distractor_count and attempts < 40:
        attempts += 1
        x1, x2 = float(rng.uniform(70, 440)), float(rng.uniform(70, 440))
        y1 = float(rng.choice([rng.uniform(55, 130), rng.uniform(380, 455)]))
        y2 = y1 + float(rng.uniform(-25, 25))
        cand = LineString([(x1, y1), (x2, y2)])
        if cand.length > 50 and not cand.buffer(6.0).intersects(safe_zone):
            distractors.append(cand)

    # Independent mathematical ground truth via Shapely union connectivity
    combined = unary_union([anchor_a, geom_left, geom_right, anchor_b])
    shapely_connected = (
        combined.geom_type == "Polygon"
        or len([g for g in getattr(combined, "geoms", []) if g.intersects(anchor_a) and g.intersects(anchor_b)]) > 0
    )
    gt = "Yes" if shapely_connected else "No"

    # Render image
    img = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), bg_color)
    draw = ImageDraw.Draw(img)
    _draw_background(draw, bg_color, grid_color, show_grid, corner_badge, nuisance_frame)

    for d_line in distractors:
        coords = list(d_line.coords)
        draw.line(coords, fill=distractor_color, width=max(3, stroke_px // 2))

    # Draw exact Shapely path polygons so rendered pixels match geometric ground truth
    draw.polygon(list(geom_left.exterior.coords), fill=path_color)
    draw.polygon(list(geom_right.exterior.coords), fill=path_color)

    # Draw anchors A and B
    font = _load_font(20)
    for cx, cy, label, fill_c in [(ax, ay, "A", (15, 23, 42)), (bx, by, "B", (15, 23, 42))]:
        r = 22
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=fill_c, outline=(255, 255, 255), width=2)
        draw.text((cx - 7, cy - 11), label, fill=(255, 255, 255), font=font)

    gap_pad = max(42.0, stroke_px * 2.5 + gap_px / 2.0)
    ev_bbox = _norm_bbox(mid_x - gap_pad, mid_y - gap_pad, mid_x + gap_pad, mid_y + gap_pad)
    ev_region = {
        "evidence_type": "continuous_bridge" if shapely_connected else "bridge_gap",
        "bbox": ev_bbox,
        "alt_bboxes": [],
        "anchor_point": [round(mid_x / CANVAS_SIZE, 4), round(mid_y / CANVAS_SIZE, 4)],
        "description": "Middle bridge zone connecting or separating path segments between anchor A and anchor B.",
    }

    return {
        "image": img,
        "question": (
            "Are anchor circle A and anchor circle B connected by a continuous blue/colored path "
            "(ignoring thin gray background gridlines or separate gray distractor bars)? "
            "Answer strictly with one word: Yes or No."
        ),
        "answer_choices": ["Yes", "No"],
        "ground_truth": gt,
        "metadata": {
            "intended_connected": is_connected,
            "shapely_connected": shapely_connected,
            "gap_requested_px": 0.0 if is_connected else gap_px,
            "gap_actual_px": round(gap_actual_px, 2),
            "stroke_px": stroke_px,
            "distractor_count": len(distractors),
            "min_edge_clearance": round(gap_actual_px, 2),
            "foreground_rgb": path_color,
            "background_rgb": bg_color,
            "condition": condition.value,
            "evidence_region": ev_region,
        },
    }


def _generate_intersection_vs_nearmiss(
    rng: np.random.Generator,
    params: dict[str, Any],
    condition: ConditionRole,
) -> dict[str, Any]:
    """Generate two smooth curves that either clearly intersect or pass within clearance_px."""
    should_intersect = bool(params["intersect"])
    clearance_px = float(params.get("clearance_px", 10.0))
    stroke_px = int(params.get("stroke_px", 8))
    distractor_count = int(params.get("distractor_count", 1))

    bg_color = tuple(params.get("bg_color", (255, 255, 255)))
    curve1_color = tuple(params.get("curve1_color", (37, 99, 235)))   # Blue
    curve2_color = tuple(params.get("curve2_color", (234, 88, 12)))   # Orange
    show_grid = bool(params.get("show_grid", False))
    corner_badge = bool(params.get("corner_badge", False))
    nuisance_frame = bool(params.get("nuisance_frame", False))
    grid_color = tuple(params.get("grid_color", (203, 213, 225)))

    xs = np.linspace(70, 442, 60)
    phase = float(params.get("phase", rng.uniform(0.0, 1.2)))
    amp1 = float(params.get("amp1", rng.uniform(45.0, 70.0)))

    # Curve 1: smooth upward/wavy curve across canvas
    ys1 = 285.0 - (xs - 70.0) * 0.22 + amp1 * np.sin((xs - 70.0) / 85.0 + phase)
    line1 = LineString(list(zip(xs, ys1)))

    if should_intersect:
        # Curve 2 crosses Curve 1 diagonally near the middle
        ys2 = 175.0 + (xs - 70.0) * 0.30 - 35.0 * np.sin((xs - 70.0) / 95.0 + phase)
        line2 = LineString(list(zip(xs, ys2)))
    else:
        # Curve 2 stays strictly above Curve 1 with exact outer-edge clearance >= clearance_px
        # Minimum center-to-center distance needed = stroke_px + clearance_px
        center_offset = stroke_px + clearance_px
        # Use a gentle arch that approaches Curve 1 at the midpoint without touching
        arch = 28.0 * ((xs - 256.0) / 186.0) ** 2
        ys2 = ys1 - center_offset - arch
        line2 = LineString(list(zip(xs, ys2)))

    geom1 = line1.buffer(stroke_px / 2.0)
    geom2 = line2.buffer(stroke_px / 2.0)
    actual_intersect = bool(geom1.intersects(geom2))
    edge_distance = float(geom1.distance(geom2))

    # Optional gray distractor lines kept far in the corners
    distractors: list[LineString] = []
    for i in range(distractor_count):
        y_base = 445.0 if i % 2 == 0 else 55.0
        d = LineString([(80.0, y_base), (430.0, y_base + float(rng.uniform(-12, 12)))])
        if not d.buffer(6.0).intersects(unary_union([geom1, geom2]).buffer(18.0)):
            distractors.append(d)

    img = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), bg_color)
    draw = ImageDraw.Draw(img)
    _draw_background(draw, bg_color, grid_color, show_grid, corner_badge, nuisance_frame)

    for d in distractors:
        draw.line(list(d.coords), fill=(148, 163, 184), width=3)

    draw.line(list(line1.coords), fill=curve1_color, width=stroke_px, joint="curve")
    draw.line(list(line2.coords), fill=curve2_color, width=stroke_px, joint="curve")

    if actual_intersect:
        inter = geom1.intersection(geom2)
        b = inter.bounds
        cx_i = (b[0] + b[2]) / 2.0
        cy_i = (b[1] + b[3]) / 2.0
        ev_bbox = _norm_bbox(b[0] - 36.0, b[1] - 36.0, b[2] + 36.0, b[3] + 36.0)
        ev_type = "curve_intersection"
    else:
        p1, p2 = nearest_points(geom1, geom2)
        cx_i = (p1.x + p2.x) / 2.0
        cy_i = (p1.y + p2.y) / 2.0
        ev_bbox = _norm_bbox(cx_i - 44.0, cy_i - 44.0, cx_i + 44.0, cy_i + 44.0)
        ev_type = "near_miss_clearance"

    ev_region = {
        "evidence_type": ev_type,
        "bbox": ev_bbox,
        "alt_bboxes": [],
        "anchor_point": [round(cx_i / CANVAS_SIZE, 4), round(cy_i / CANVAS_SIZE, 4)],
        "description": "Intersection crossing or minimum-clearance region between the blue and orange curves.",
    }

    gt = "Yes" if actual_intersect else "No"
    return {
        "image": img,
        "question": (
            "Do the blue curve and the orange curve intersect or touch each other at any point? "
            "Answer strictly with one word: Yes or No."
        ),
        "answer_choices": ["Yes", "No"],
        "ground_truth": gt,
        "metadata": {
            "intended_intersect": should_intersect,
            "shapely_intersect": actual_intersect,
            "clearance_requested_px": 0.0 if should_intersect else clearance_px,
            "edge_distance_px": round(edge_distance, 2),
            "stroke_px": stroke_px,
            "distractor_count": len(distractors),
            "foreground_rgb": curve1_color,
            "background_rgb": bg_color,
            "condition": condition.value,
            "evidence_region": ev_region,
        },
    }


def _generate_enclosure_check(
    rng: np.random.Generator,
    params: dict[str, Any],
    condition: ConditionRole,
) -> dict[str, Any]:
    """Generate a polygonal ring with/without an opening gap around target dot X."""
    is_closed = bool(params["closed"])
    gap_deg = float(params.get("gap_deg", 28.0))
    stroke_px = int(params.get("stroke_px", 10))
    n_sides = int(params.get("n_sides", 24))
    gap_angle_deg = float(params.get("gap_angle_deg", rng.uniform(0, 360)))

    bg_color = tuple(params.get("bg_color", (255, 255, 255)))
    ring_color = tuple(params.get("ring_color", (15, 118, 110)))  # Teal
    dot_color = tuple(params.get("dot_color", (220, 38, 38)))     # Red
    show_grid = bool(params.get("show_grid", False))
    corner_badge = bool(params.get("corner_badge", False))
    nuisance_frame = bool(params.get("nuisance_frame", False))
    grid_color = tuple(params.get("grid_color", (203, 213, 225)))

    cx, cy = 256.0, 256.0
    radius = 135.0
    # Target point X slightly off-center inside the ring
    px = cx + float(params.get("dot_dx", rng.uniform(-35, 35)))
    py = cy + float(params.get("dot_dy", rng.uniform(-35, 35)))

    angles = np.linspace(0, 2 * math.pi, n_sides, endpoint=False)
    # Add subtle deterministic radial wobble so shapes vary organically
    radii = radius + np.array([float(rng.uniform(-12, 12)) for _ in range(n_sides)])
    pts = [(cx + r * math.cos(a), cy + r * math.sin(a)) for r, a in zip(radii, angles)]

    if is_closed:
        ring_poly = Polygon(pts)
        inside_closed = bool(ring_poly.contains(Point(px, py)))
        gap_arc_px = 0.0
    else:
        # Remove vertices within gap_deg around gap_angle_deg
        open_pts = []
        gap_rad = math.radians(gap_angle_deg)
        half_gap = math.radians(gap_deg) / 2.0
        # Sort points starting right after the gap so the open polyline doesn't bridge the gap
        shifted = []
        for idx, a in enumerate(angles):
            diff = (a - gap_rad + math.pi) % (2 * math.pi) - math.pi
            if abs(diff) > half_gap:
                rel = (a - (gap_rad + half_gap)) % (2 * math.pi)
                shifted.append((rel, pts[idx]))
        shifted.sort(key=lambda item: item[0])
        open_pts = [p for _, p in shifted]
        inside_closed = False
        if len(open_pts) >= 2:
            gap_arc_px = float(Point(open_pts[0]).distance(Point(open_pts[-1]))) - stroke_px
        else:
            gap_arc_px = 0.0

    img = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), bg_color)
    draw = ImageDraw.Draw(img)
    _draw_background(draw, bg_color, grid_color, show_grid, corner_badge, nuisance_frame)

    if is_closed:
        draw.line(pts + [pts[0]], fill=ring_color, width=stroke_px, joint="curve")
    else:
        draw.line(open_pts, fill=ring_color, width=stroke_px, joint="curve")

    r_dot = 12
    draw.ellipse([(px - r_dot, py - r_dot), (px + r_dot, py + r_dot)], fill=dot_color)
    font = _load_font(18)
    draw.text((px + 15, py - 10), "X", fill=(15, 23, 42), font=font)

    if inside_closed:
        b = ring_poly.bounds
        ev_bbox = _norm_bbox(b[0] - 12.0, b[1] - 12.0, b[2] + 12.0, b[3] + 12.0)
        ex, ey = px, py
        ev_type = "closed_enclosure"
        alt_boxes = [_norm_bbox(px - 36.0, py - 36.0, px + 36.0, py + 36.0)]
    else:
        if len(open_pts) >= 2:
            ex = (open_pts[0][0] + open_pts[-1][0]) / 2.0
            ey = (open_pts[0][1] + open_pts[-1][1]) / 2.0
        else:
            ex, ey = cx, cy
        pad_g = max(44.0, gap_arc_px * 0.65)
        ev_bbox = _norm_bbox(ex - pad_g, ey - pad_g, ex + pad_g, ey + pad_g)
        ev_type = "ring_opening_gap"
        alt_boxes = [_norm_bbox(px - 36.0, py - 36.0, px + 36.0, py + 36.0)]

    ev_region = {
        "evidence_type": ev_type,
        "bbox": ev_bbox,
        "alt_bboxes": alt_boxes,
        "anchor_point": [round(ex / CANVAS_SIZE, 4), round(ey / CANVAS_SIZE, 4)],
        "description": "Closed boundary around dot X or opening gap along the perimeter.",
    }

    gt = "Yes" if inside_closed else "No"
    return {
        "image": img,
        "question": (
            "Is the red dot labeled X enclosed inside a completely closed teal boundary with zero openings or gaps? "
            "Answer strictly with one word: Yes or No."
        ),
        "answer_choices": ["Yes", "No"],
        "ground_truth": gt,
        "metadata": {
            "intended_closed": is_closed,
            "shapely_inside_closed": inside_closed,
            "gap_deg": 0.0 if is_closed else gap_deg,
            "gap_arc_px": round(max(0.0, gap_arc_px), 2),
            "stroke_px": stroke_px,
            "foreground_rgb": ring_color,
            "background_rgb": bg_color,
            "condition": condition.value,
            "evidence_region": ev_region,
        },
    }


def generate_topology_task(
    task_id: str,
    family_id: str,
    subtask: str,
    condition: ConditionRole,
    seed: int,
    params: dict[str, Any],
    output_dir: Path,
) -> TaskSpec:
    """Generate and persist a deterministic Topology TaskSpec + PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if subtask == "gap_vs_connected":
        built = _generate_gap_vs_connected(rng, params, condition)
    elif subtask == "intersection_vs_nearmiss":
        built = _generate_intersection_vs_nearmiss(rng, params, condition)
    elif subtask == "enclosure_check":
        built = _generate_enclosure_check(rng, params, condition)
    else:
        raise ValueError(f"Unsupported topology subtask: {subtask}")

    img_path = output_dir / f"{task_id}.png"
    built["image"].save(img_path, format="PNG")

    return TaskSpec(
        task_id=task_id,
        family_id=family_id,
        domain=Domain.TOPOLOGY,
        subtask=subtask,
        condition=condition,
        seed=seed,
        params=params,
        question=built["question"],
        answer_choices=built["answer_choices"],
        ground_truth=built["ground_truth"],
        image_path=str(img_path),
        image_sha256=_sha256_file(img_path),
        metadata=built["metadata"],
    )
