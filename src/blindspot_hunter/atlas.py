"""Module 6: Perceptual Robustness Atlas (Publication Charts + Standalone HTML Report for Exp 1-5)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from blindspot_hunter.schemas import (
    BoundaryExperimentResult,
    DomainMetrics,
    InterventionFamily,
    ModelPrediction,
)


def plot_causal_metrics(summaries: list[DomainMetrics], out_path: Path) -> None:
    """Plot overall causal reliability metrics across evaluated models."""
    overall = [s for s in summaries if s.scope == "overall"]
    if not overall:
        return

    models = [s.model_id for s in overall]
    metric_keys = [
        ("baseline_acc", "Baseline (A)"),
        ("intervention_sensitivity", "Sensitivity IS (B)"),
        ("nuisance_invariance", "Invariance NI (C)"),
        ("twin_consistency_score", "TCS (A&B)"),
        ("causal_perception_reliability", "CPR (A&B&C)"),
        ("prior_bias_rate", "Prior Bias Rate"),
    ]

    x = np.arange(len(metric_keys))
    width = 0.72 / max(len(models), 1)
    colors = ["#2563EB", "#0D9488", "#EA580C", "#7C3AED"]

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=140)
    for idx, m_sum in enumerate(overall):
        vals = [getattr(m_sum, k) * 100.0 for k, _ in metric_keys]
        offset = (idx - (len(models) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.9,
            label=m_sum.model_id,
            color=colors[idx % len(colors)],
            edgecolor="#0F172A",
            linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.5,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metric_keys], fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)", fontsize=10)
    ax.set_title("Experiment 2 — Causal Perception Forensics (IS, NI, TCS & CPR)", fontsize=12, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_failure_taxonomy(summaries: list[DomainMetrics], out_path: Path) -> None:
    """Plot observable Failure Fingerprint Taxonomy across models."""
    overall = [s for s in summaries if s.scope == "overall"]
    all_cats = sorted({cat for s in overall for cat in s.failure_taxonomy_counts})
    if not overall or not all_cats:
        return

    y = np.arange(len(all_cats))
    height = 0.72 / max(len(overall), 1)
    colors = ["#DC2626", "#2563EB", "#D97706", "#059669"]

    fig, ax = plt.subplots(figsize=(9.5, max(3.8, 0.55 * len(all_cats) + 1.5)), dpi=140)
    for idx, s in enumerate(overall):
        counts = [s.failure_taxonomy_counts.get(cat, 0) for cat in all_cats]
        offset = (idx - (len(overall) - 1) / 2.0) * height
        ax.barh(y + offset, counts, height=height * 0.88, label=s.model_id, color=colors[idx % len(colors)])

    ax.set_yticks(y)
    ax.set_yticklabels([c.replace("_", " ").title() for c in all_cats], fontsize=9)
    ax.set_xlabel("Observed Failure Count", fontsize=10)
    ax.set_title("Observable Failure Fingerprint Taxonomy", fontsize=12, fontweight="bold")
    ax.xaxis.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_adaptive_boundary(exp: BoundaryExperimentResult, out_path: Path) -> None:
    """Plot 2D Failure Contour + Budget-vs-Boundary-Error Curve (Grid vs Random vs Adaptive)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=140)

    b0, b1 = exp.param_bounds[0], exp.param_bounds[1]
    X_adap = np.array([
        [(p.theta[0] - b0[0]) / max(b0[1] - b0[0], 1e-9), (p.theta[1] - b1[0]) / max(b1[1] - b1[0], 1e-9)]
        for p in exp.adaptive_points
    ])
    y_adap = np.array([p.accuracy for p in exp.adaptive_points])

    kernel = Matern(length_scale=0.35, nu=2.5) + WhiteKernel(noise_level=0.03, noise_level_bounds=(1e-3, 0.25))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, random_state=42).fit(X_adap, y_adap)

    g0 = np.linspace(0, 1, 45)
    g1 = np.linspace(0, 1, 45)
    uu, vv = np.meshgrid(g0, g1)
    Z, _ = gp.predict(np.column_stack([uu.ravel(), vv.ravel()]), return_std=True)
    Z = np.clip(Z.reshape(uu.shape), 0.0, 1.0)

    X_real = b0[0] + uu * (b0[1] - b0[0])
    Y_real = b1[0] + vv * (b1[1] - b1[0])
    cf = ax1.contourf(X_real, Y_real, Z, levels=np.linspace(0, 1, 11), cmap="RdYlGn", alpha=0.88)
    ax1.contour(X_real, Y_real, Z, levels=[exp.threshold_tau], colors=["#0F172A"], linewidths=2.2, linestyles="--")

    pts_x = [p.theta[0] for p in exp.adaptive_points]
    pts_y = [p.theta[1] for p in exp.adaptive_points]
    ax1.scatter(pts_x, pts_y, c="#0F172A", s=28, edgecolors="#FFFFFF", linewidths=0.8, label="Adaptive Queries")
    fig.colorbar(cf, ax=ax1, label="Estimated Accuracy P(θ)")
    ax1.set_xlabel(exp.param_names[0], fontsize=10)
    ax1.set_ylabel(exp.param_names[1], fontsize=10)
    ax1.set_title(f"{exp.domain}/{exp.subtask} (τ={exp.threshold_tau:.2f})\n{exp.model_id}", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)

    budgets = [r["budget"] for r in exp.budget_curve]
    ax2.plot(budgets, [r["grid_error"] for r in exp.budget_curve], "o--", label=f"Fixed Grid (AU-BEQC={exp.au_beqc['grid']:.3f})", color="#64748B")
    ax2.plot(budgets, [r["random_error"] for r in exp.budget_curve], "s:", label=f"Random (AU-BEQC={exp.au_beqc['random']:.3f})", color="#D97706")
    ax2.plot(budgets, [r["adaptive_error"] for r in exp.budget_curve], "^-", linewidth=2.2, label=f"Adaptive Straddle (AU-BEQC={exp.au_beqc['adaptive']:.3f})", color="#2563EB")
    ax2.set_xlabel("Query Budget (Configurations Evaluated)", fontsize=10)
    ax2.set_ylabel("Boundary Classification Error", fontsize=10)
    ax2.set_ylim(-0.02, 0.65)
    ax2.set_title("Query Efficiency: Boundary Error vs Budget", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def generate_html_atlas(
    output_dir: Path,
    dataset_report: dict[str, Any],
    families: list[InterventionFamily],
    predictions: list[ModelPrediction],
    summaries: list[DomainMetrics],
    boundary_exps: list[BoundaryExperimentResult],
    pilot_report: dict[str, Any],
    multi_seed_summaries: list[dict[str, Any]] | None = None,
    binary_1d_results: list[dict[str, Any]] | None = None,
    heldout_results: list[dict[str, Any]] | None = None,
    repeat_stability: dict[str, Any] | None = None,
) -> Path:
    """Build standalone interactive Perceptual Robustness Atlas HTML report covering Exp 1-5."""
    atlas_dir = output_dir / "atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    causal_img = atlas_dir / "causal_metrics_comparison.png"
    tax_img = atlas_dir / "failure_taxonomy.png"
    plot_causal_metrics(summaries, causal_img)
    plot_failure_taxonomy(summaries, tax_img)

    boundary_imgs: list[tuple[BoundaryExperimentResult, Path]] = []
    for i, exp in enumerate(boundary_exps):
        b_img = atlas_dir / f"adaptive_boundary_{i}.png"
        plot_adaptive_boundary(exp, b_img)
        boundary_imgs.append((exp, b_img))

    # Exp 2 Table
    metric_rows = []
    for s in summaries:
        if s.scope in ("overall", "topology", "charts"):
            metric_rows.append(
                f"<tr><td><b>{html.escape(s.model_id)}</b></td>"
                f"<td>{html.escape(s.scope)}</td>"
                f"<td>{s.n_families}</td>"
                f"<td>{s.baseline_acc*100:.1f}%</td>"
                f"<td>{s.intervention_sensitivity*100:.1f}%</td>"
                f"<td>{s.nuisance_invariance*100:.1f}%</td>"
                f"<td>{s.twin_consistency_score*100:.1f}%</td>"
                f"<td><b>{s.causal_perception_reliability*100:.1f}%</b> "
                f"<span class='ci'>[{s.cpr_ci95[0]*100:.0f}–{s.cpr_ci95[1]*100:.0f}%]</span></td>"
                f"<td>{s.prior_bias_rate*100:.1f}%</td></tr>"
            )

    # Exp 3 Multi-seed table
    ms_rows = []
    for ms in multi_seed_summaries or []:
        au = ms["au_beqc_stats"]
        qt = ms["mean_queries_to_tolerance"]
        ms_rows.append(
            f"<tr><td><b>{html.escape(ms['model_id'])}</b></td>"
            f"<td>{html.escape(ms['domain'])} / {html.escape(ms['subtask'])}</td>"
            f"<td>{au['grid']['mean']:.3f} ± {au['grid']['std']:.3f}</td>"
            f"<td>{au['random']['mean']:.3f} ± {au['random']['std']:.3f}</td>"
            f"<td><b>{au['adaptive']['mean']:.3f} ± {au['adaptive']['std']:.3f}</b></td>"
            f"<td>{qt['adaptive'] if qt['adaptive'] is not None else 'N/A'} vs {qt['grid'] if qt['grid'] is not None else 'N/A'}</td>"
            f"<td>{ms['mean_runtime_sec']}s</td></tr>"
        )

    # Exp 5 Held-out table
    ho_rows = []
    for ho in heldout_results or []:
        ho_rows.append(
            f"<tr><td><b>{html.escape(ho['model_id'])}</b></td>"
            f"<td>{html.escape(ho['domain'])} / {html.escape(ho['subtask'])}</td>"
            f"<td>{ho['n_heldout']}</td>"
            f"<td>{ho['calibration_mae']:.3f}</td>"
            f"<td>{ho['brier_score']:.3f}</td>"
            f"<td><b>{ho['failure_region_accuracy']*100:.1f}%</b></td></tr>"
        )

    # Exp 4 Real-World Pilot table
    pilot_sum_rows = []
    for ps in pilot_report.get("model_summaries", []):
        syn = f"{ps['synthetic_charts_baseline_acc']*100:.1f}%" if ps.get("synthetic_charts_baseline_acc") is not None else "N/A"
        ci = ps["real_ci95"]
        pilot_sum_rows.append(
            f"<tr><td><b>{html.escape(ps['model_id'])}</b></td>"
            f"<td>{ps['n_real_charts']}</td>"
            f"<td><b>{ps['real_accuracy']*100:.1f}%</b> <span class='ci'>[{ci[0]*100:.0f}–{ci[1]*100:.0f}%]</span></td>"
            f"<td>{syn}</td></tr>"
        )

    # Sample triplets
    pred_lookup = {(p.model_id, p.task_id): p for p in predictions}
    model_ids = sorted({s.model_id for s in summaries})
    triplet_cards = []
    for fam in families[:4]:
        rel_a = Path("..") / Path(fam.baseline.image_path).relative_to(output_dir)
        rel_b = Path("..") / Path(fam.meaningful.image_path).relative_to(output_dir)
        rel_c = Path("..") / Path(fam.nuisance.image_path).relative_to(output_dir)
        pred_badges = []
        for m in model_ids:
            pa = pred_lookup.get((m, fam.baseline.task_id))
            pb = pred_lookup.get((m, fam.meaningful.task_id))
            pc = pred_lookup.get((m, fam.nuisance.task_id))
            if pa and pb and pc:
                pred_badges.append(
                    f"<div class='pred-row'><code>{html.escape(m)}</code>: "
                    f"A={html.escape(pa.parsed_answer)} ({'OK' if pa.is_correct else 'FAIL'}) | "
                    f"B={html.escape(pb.parsed_answer)} ({'OK' if pb.is_correct else 'FAIL'}) | "
                    f"C={html.escape(pc.parsed_answer)} ({'OK' if pc.is_correct else 'FAIL'})</div>"
                )
        triplet_cards.append(
            f"""
            <div class="card">
              <h3>{html.escape(fam.family_id)} <span class="tag">{html.escape(fam.domain.value)} / {html.escape(fam.subtask)}</span></h3>
              <p class="q">{html.escape(fam.baseline.question)}</p>
              <div class="triplet-grid">
                <div><img src="{rel_a}" alt="Baseline A"/><div class="cap"><b>Baseline (A)</b><br/>GT: {html.escape(fam.baseline.ground_truth)}</div></div>
                <div><img src="{rel_b}" alt="Meaningful B"/><div class="cap"><b>Meaningful (B)</b><br/>GT: {html.escape(fam.meaningful.ground_truth)}</div></div>
                <div><img src="{rel_c}" alt="Nuisance C"/><div class="cap"><b>Nuisance (C)</b><br/>GT: {html.escape(fam.nuisance.ground_truth)}</div></div>
              </div>
              {''.join(pred_badges)}
            </div>
            """
        )

    rej_rows = "".join(
        f"<li><code>{html.escape(r['family_id'])}</code>: {html.escape('; '.join(r['notes']))}</li>"
        for r in dataset_report.get("rejected_candidates", [])
    )

    b1d_rows = "".join(
        f"<li><code>{html.escape(b['model_id'])}</code> ({html.escape(b['domain'])}/{html.escape(b['subtask'])}): "
        f"monotonic={b['monotonic_verified']}, threshold={b.get('estimated_threshold')}</li>"
        for b in (binary_1d_results or [])
    )

    rep_rows = "".join(
        f"<li><code>{html.escape(m)}</code>: {info['repeats']}x repeats, exact agreement = <b>{info['exact_repeat_agreement']*100:.1f}%</b></li>"
        for m, info in (repeat_stability or {}).items()
    )

    boundary_blocks = "".join(
        f"""
        <div class="card">
          <h3>{html.escape(exp.model_id)} — {html.escape(exp.domain)} / {html.escape(exp.subtask)}</h3>
          <p>{html.escape(exp.discovered_cliff_summary)}</p>
          <p>AU-BEQC (lower is better): Grid=<b>{exp.au_beqc['grid']:.3f}</b> | Random=<b>{exp.au_beqc['random']:.3f}</b> | Adaptive Straddle=<b>{exp.au_beqc['adaptive']:.3f}</b></p>
          <img class="wide" src="{img.name}" alt="Boundary plot"/>
        </div>
        """
        for exp, img in boundary_imgs
    )

    div_audit = dataset_report.get("diversity_audit", {})

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>BlindSpot Hunter — Perceptual Robustness Atlas</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0B1120; color: #E2E8F0; margin: 0; padding: 28px; line-height: 1.5; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ color: #38BDF8; margin-bottom: 4px; }}
  .sub {{ color: #94A3B8; margin-bottom: 24px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: #111827; border: 1px solid #1E293B; border-radius: 10px; padding: 14px 16px; }}
  .kpi .v {{ font-size: 26px; font-weight: 700; color: #38BDF8; }}
  .card {{ background: #111827; border: 1px solid #1E293B; border-radius: 10px; padding: 18px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ border-bottom: 1px solid #1E293B; padding: 9px 10px; text-align: left; }}
  th {{ color: #94A3B8; font-weight: 600; }}
  .ci {{ color: #94A3B8; font-size: 12px; }}
  .triplet-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 12px 0; }}
  .triplet-grid img, img.wide {{ width: 100%; border-radius: 8px; background: #fff; }}
  .cap {{ font-size: 13px; color: #CBD5E1; margin-top: 6px; text-align: center; }}
  .tag {{ background: #1E293B; color: #38BDF8; font-size: 12px; padding: 3px 8px; border-radius: 99px; margin-left: 8px; }}
  .pred-row {{ font-size: 13px; color: #CBD5E1; background: #0F172A; padding: 6px 10px; border-radius: 6px; margin-top: 6px; }}
  .q {{ color: #CBD5E1; font-size: 14px; }}
  code {{ color: #7DD3FC; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>BlindSpot Hunter — Perceptual Robustness Atlas</h1>
  <div class="sub">Causal Perception Forensics (Baseline A, Meaningful B, Nuisance C), Multi-Seed Adaptive Boundary Discovery &amp; Synthetic-to-Real Transfer</div>

  <div class="kpi-row">
    <div class="kpi"><div>Accepted Causal Families</div><div class="v">{len(families)}</div></div>
    <div class="kpi"><div>Unique Image Ratio</div><div class="v">{div_audit.get('unique_image_ratio', 1.0)*100:.0f}%</div></div>
    <div class="kpi"><div>Validator Rejected</div><div class="v">{len(dataset_report.get('rejected_candidates', []))}</div></div>
    <div class="kpi"><div>Real-World CC-BY Charts</div><div class="v">{pilot_report.get('evaluated_charts', 0)} / 15</div></div>
  </div>

  <div class="card">
    <h2>Experiment 1 — Ground-Truth Validity, Rejection Audit &amp; Diversity</h2>
    <p>Total tasks: <b>{div_audit.get('total_tasks', len(families)*3)}</b> | Unique SHA-256 images: <b>{div_audit.get('unique_images', 0)}</b> | Acceptance rate: <b>{dataset_report.get('acceptance_rate', 0)*100:.1f}%</b></p>
    <ul>{rej_rows or '<li>Zero rejected candidates.</li>'}</ul>
  </div>

  <div class="card">
    <h2>Experiment 2 — Counterfactual Causal Reliability (TCS = A&amp;B | CPR = A&amp;B&amp;C, 95% Wilson CI)</h2>
    <table>
      <thead><tr><th>Model</th><th>Scope</th><th>Families</th><th>Baseline (A)</th><th>IS (B)</th><th>NI (C)</th><th>TCS (A&amp;B)</th><th>CPR (A&amp;B&amp;C)</th><th>Prior Bias</th></tr></thead>
      <tbody>{''.join(metric_rows)}</tbody>
    </table>
    <ul>{rep_rows}</ul>
    <p style="color:#94A3B8;font-size:12px;">Note: Models prefixed with <code>sim-</code> are explicitly calibrated offline reference profiles for reproducible pipeline verification; live VLM runs carry exact API model IDs.</p>
    <img class="wide" src="causal_metrics_comparison.png" alt="Causal metrics" style="margin-top:12px;"/>
  </div>

  {f'<div class="card"><h2>Observable Failure Fingerprint Taxonomy</h2><img class="wide" src="failure_taxonomy.png" alt="Taxonomy"/></div>' if tax_img.exists() else ''}

  <div class="card">
    <h2>Experiment 3 — Multi-Seed Adaptive Search Efficiency (AU-BEQC Mean ± Std &amp; 1D Monotonic Verification)</h2>
    <table>
      <thead><tr><th>Model</th><th>Domain / Subtask</th><th>Grid AU-BEQC</th><th>Random AU-BEQC</th><th>Adaptive Straddle AU-BEQC</th><th>Queries to &le;0.12 Err (Adp vs Grid)</th><th>Runtime</th></tr></thead>
      <tbody>{''.join(ms_rows)}</tbody>
    </table>
    <h3 style="margin-top:14px;">1D Monotonic Binary Search Check</h3>
    <ul>{b1d_rows}</ul>
  </div>
  {boundary_blocks}

  <div class="card">
    <h2>Experiment 4 — Synthetic-to-Real Pilot Study (15 Open-Access CC-BY 4.0 Charts)</h2>
    <p>Status: <b>{html.escape(str(pilot_report.get('status')))}</b> | Sampling: {html.escape(str(pilot_report.get('sampling_criteria', '')))}</p>
    <table>
      <thead><tr><th>Model</th><th>Real Charts</th><th>Real-World Accuracy (95% Wilson CI)</th><th>Synthetic Charts Baseline (A)</th></tr></thead>
      <tbody>{''.join(pilot_sum_rows)}</tbody>
    </table>
    <p style="color:#94A3B8;font-size:12px;margin-top:8px;">{html.escape(str(pilot_report.get('limitations', '')))}</p>
  </div>

  <div class="card">
    <h2>Experiment 5 — Held-Out Generalization on Unseen Parameter Configurations</h2>
    <table>
      <thead><tr><th>Model</th><th>Domain / Subtask</th><th>Held-Out Points</th><th>Calibration MAE</th><th>Brier Score</th><th>Failure-Region Accuracy</th></tr></thead>
      <tbody>{''.join(ho_rows)}</tbody>
    </table>
  </div>

  <h2>Sample Causal Triplets (Baseline A &rarr; Meaningful B &rarr; Nuisance C)</h2>
  {''.join(triplet_cards)}

  <div class="card">
    <h2>Research Limitations &amp; Integrity</h2>
    <ul>
      <li>All metrics measure observable model behaviour and do not claim internal neural mechanisms.</li>
      <li>Synthetic task performance does not establish universal real-world performance; the 15-chart CC-BY pilot is an exploratory transfer study.</li>
      <li>Simulated reference profiles (<code>sim-*</code>) are strictly labeled and separated from live VLM API evaluations.</li>
    </ul>
  </div>
</div>
</body>
</html>"""

    html_path = atlas_dir / "robustness_atlas.html"
    html_path.write_text(html_content, encoding="utf-8")
    return html_path
