"""Module 5: Adaptive Failure-Boundary Discovery (GP Straddle Level-Set Search vs Grid & Random)."""

from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from blindspot_hunter.cache import ResponseCache
from blindspot_hunter.generators.charts import generate_chart_task
from blindspot_hunter.generators.topology import generate_topology_task
from blindspot_hunter.models import BaseVLMClient, evaluate_task_with_cache
from blindspot_hunter.schemas import BoundaryExperimentResult, BoundaryPoint, ConditionRole


def _build_param_task(
    domain: str,
    subtask: str,
    theta: tuple[float, float],
    trial: int,
    t_seed: int,
    work_dir: Path,
):
    task_id = f"hunt_{subtask}_{theta[0]:.2f}_{theta[1]:.2f}_t{trial}".replace(".", "p")
    if domain == "topology" and subtask == "gap_vs_connected":
        params = {
            "connected": False,
            "gap_px": float(theta[0]),
            "distractor_count": int(round(theta[1])),
            "stroke_px": 10,
        }
        return generate_topology_task(task_id, task_id, subtask, ConditionRole.BASELINE, t_seed, params, work_dir)
    if domain == "charts" and subtask == "close_bars":
        params = {
            "winner_idx": trial % 5,
            "runner_up_idx": (trial + 2) % 5,
            "delta": float(theta[0]),
            "clutter_level": float(theta[1]),
        }
        return generate_chart_task(task_id, task_id, subtask, ConditionRole.BASELINE, t_seed, params, work_dir)
    raise ValueError(f"Adaptive boundary search does not support {domain}/{subtask}")


def _evaluate_param_batch(
    client: BaseVLMClient,
    domain: str,
    subtask: str,
    thetas_and_seeds: list[tuple[tuple[float, float], int]],
    n_trials: int,
    work_dir: Path,
    cache: ResponseCache | None = None,
) -> list[float]:
    """Build deterministic PNGs on main thread, then evaluate VLM calls concurrently."""
    built: list[tuple[int, Any]] = []
    for idx, (theta, base_seed) in enumerate(thetas_and_seeds):
        for trial in range(n_trials):
            t_seed = base_seed + trial * 1009 + int(round(theta[0] * 100)) + int(round(theta[1] * 1000))
            built.append((idx, _build_param_task(domain, subtask, theta, trial, t_seed, work_dir)))

    max_workers = int(os.environ.get("BLINDSPOT_CONCURRENCY", "1"))
    if client.is_simulated or len(built) <= 1 or max_workers <= 1:
        preds = [evaluate_task_with_cache(client, t, cache=cache, temperature=0.0) for _, t in built]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            preds = list(pool.map(lambda item: evaluate_task_with_cache(client, item[1], cache=cache, temperature=0.0), built))

    hits_per_idx = [0] * len(thetas_and_seeds)
    for (idx, _), pred in zip(built, preds):
        if pred.is_correct:
            hits_per_idx[idx] += 1
    return [h / max(n_trials, 1) for h in hits_per_idx]


def _evaluate_param_point(
    client: BaseVLMClient,
    domain: str,
    subtask: str,
    theta: tuple[float, float],
    n_trials: int,
    seed: int,
    work_dir: Path,
    cache: ResponseCache | None = None,
) -> float:
    """Evaluate empirical pass rate P(theta) across n_trials independent seeds."""
    return _evaluate_param_batch(client, domain, subtask, [(theta, seed)], n_trials, work_dir, cache)[0]


def _fit_gp(X_norm: np.ndarray, y: np.ndarray) -> GaussianProcessRegressor:
    kernel = Matern(length_scale=0.35, nu=2.5) + WhiteKernel(noise_level=0.03, noise_level_bounds=(1e-3, 0.25))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, n_restarts_optimizer=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        gp.fit(X_norm, y)
    return gp


def _boundary_error(
    sampled_points: list[BoundaryPoint],
    ref_grid_X_norm: np.ndarray,
    ref_grid_y: np.ndarray,
    bounds: list[tuple[float, float]],
    tau: float,
) -> tuple[float, float]:
    """Compute (boundary classification error rate, probability MAE) against reference surface."""
    if len(sampled_points) < 3:
        return (0.5, 0.5)

    X = np.array([
        [
            (p.theta[d] - bounds[d][0]) / max(bounds[d][1] - bounds[d][0], 1e-9)
            for d in range(2)
        ]
        for p in sampled_points
    ])
    y = np.array([p.accuracy for p in sampled_points])
    gp = _fit_gp(X, y)
    mu, _ = gp.predict(ref_grid_X_norm, return_std=True)
    mu = np.clip(mu, 0.0, 1.0)

    true_fail = ref_grid_y < tau
    pred_fail = mu < tau
    cls_err = float(np.mean(true_fail != pred_fail))
    prob_mae = float(np.mean(np.abs(mu - ref_grid_y)))
    return round(cls_err, 4), round(prob_mae, 4)


def _domain_space(domain: str, subtask: str) -> tuple[list[str], list[tuple[float, float]]]:
    if domain == "topology" and subtask == "gap_vs_connected":
        return ["gap_px", "distractor_count"], [(2.0, 12.0), (0.0, 6.0)]
    if domain == "charts" and subtask == "close_bars":
        return ["delta", "clutter_level"], [(1.2, 10.0), (0.1, 0.95)]
    raise ValueError(f"Unsupported boundary hunt task: {domain}/{subtask}")


def run_adaptive_boundary_experiment(
    client: BaseVLMClient,
    output_dir: Path,
    domain: str = "topology",
    subtask: str = "gap_vs_connected",
    tau: float = 0.80,
    max_queries: int = 28,
    n_trials_per_point: int = 2,
    grid_side: int = 7,
    seed: int = 42,
    cache: ResponseCache | None = None,
    precomputed_grid: tuple[np.ndarray, np.ndarray, list[BoundaryPoint]] | None = None,
) -> BoundaryExperimentResult:
    """Compare Fixed-Grid vs Random vs Adaptive GP Straddle Search for F_tau discovery."""
    work_dir = output_dir / "hunt_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    param_names, bounds = _domain_space(domain, subtask)

    def norm_to_theta(u: np.ndarray) -> tuple[float, float]:
        t0 = bounds[0][0] + float(u[0]) * (bounds[0][1] - bounds[0][0])
        t1 = bounds[1][0] + float(u[1]) * (bounds[1][1] - bounds[1][0])
        if param_names[1] == "distractor_count":
            t1 = float(round(t1))
        return (round(t0, 2), round(t1, 2))

    # 1. Reference evaluation surface (shared across seeds when provided)
    if precomputed_grid is not None:
        ref_X_norm, ref_y, grid_points = precomputed_grid
    else:
        g0 = np.linspace(0.0, 1.0, grid_side)
        g1 = np.linspace(0.0, 1.0, grid_side)
        uu, vv = np.meshgrid(g0, g1)
        ref_X_norm = np.column_stack([uu.ravel(), vv.ravel()])
        grid_thetas = [(norm_to_theta(u), seed + 10) for u in ref_X_norm]
        ref_y_list = _evaluate_param_batch(client, domain, subtask, grid_thetas, n_trials_per_point, work_dir, cache)
        grid_points = [
            BoundaryPoint(theta=[th[0], th[1]], accuracy=acc, n_trials=n_trials_per_point, strategy="grid", step_idx=idx)
            for idx, ((th, _), acc) in enumerate(zip(grid_thetas, ref_y_list))
        ]
        ref_y = np.array(ref_y_list)

    # 2. Random sampling baseline (up to max_queries)
    rng = np.random.default_rng(seed)
    rand_thetas = [(norm_to_theta(rng.uniform(0.0, 1.0, size=2)), seed + 500 + step) for step in range(max_queries)]
    rand_accs = _evaluate_param_batch(client, domain, subtask, rand_thetas, n_trials_per_point, work_dir, cache)
    random_points = [
        BoundaryPoint(theta=[th[0], th[1]], accuracy=acc, n_trials=n_trials_per_point, strategy="random", step_idx=step)
        for step, ((th, _), acc) in enumerate(zip(rand_thetas, rand_accs))
    ]

    # 3. Adaptive Straddle Level-Set GP Search
    # Initial 5 space-filling points (corners + center) evaluated as one batch
    init_u = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9], [0.5, 0.5]])
    init_thetas = [(norm_to_theta(u), seed + 1000 + step) for step, u in enumerate(init_u)]
    init_accs = _evaluate_param_batch(client, domain, subtask, init_thetas, n_trials_per_point, work_dir, cache)
    adaptive_points: list[BoundaryPoint] = []
    X_obs: list[list[float]] = []
    y_obs: list[float] = []

    for step, (u, (th, _), acc) in enumerate(zip(init_u, init_thetas, init_accs)):
        adaptive_points.append(
            BoundaryPoint(theta=[th[0], th[1]], accuracy=acc, n_trials=n_trials_per_point, strategy="adaptive", step_idx=step)
        )
        X_obs.append([float(u[0]), float(u[1])])
        y_obs.append(acc)

    # Candidate pool for acquisition maximization (dense 21x21 normalized grid)
    c0 = np.linspace(0.0, 1.0, 21)
    c1 = np.linspace(0.0, 1.0, 21)
    cu, cv = np.meshgrid(c0, c1)
    cand_norm = np.column_stack([cu.ravel(), cv.ravel()])

    for step in range(len(init_u), max_queries):
        gp = _fit_gp(np.array(X_obs), np.array(y_obs))
        mu, sigma = gp.predict(cand_norm, return_std=True)
        # Straddle heuristic for level-set F_tau estimation:
        # high uncertainty sigma(theta) near boundary |mu(theta) - tau| -> 0
        straddle = 1.96 * sigma - np.abs(mu - tau)
        # Small diversity penalty against already sampled exact coordinates
        obs_arr = np.array(X_obs)
        dists = np.min(np.linalg.norm(cand_norm[:, None, :] - obs_arr[None, :, :], axis=2), axis=1)
        straddle = np.where(dists < 0.04, -1e9, straddle)
        best_idx = int(np.argmax(straddle))
        u_next = cand_norm[best_idx]
        th = norm_to_theta(u_next)
        acc = _evaluate_param_point(client, domain, subtask, th, n_trials_per_point, seed + 1000 + step, work_dir, cache)
        adaptive_points.append(
            BoundaryPoint(theta=[th[0], th[1]], accuracy=acc, n_trials=n_trials_per_point, strategy="adaptive", step_idx=step)
        )
        X_obs.append([float(u_next[0]), float(u_next[1])])
        y_obs.append(acc)

    # 4. Budget-vs-Error Curve & AU-BEQC
    checkpoints = [b for b in [6, 10, 14, 18, 22, 26, max_queries] if b <= max_queries]
    checkpoints = sorted(set(checkpoints))
    budget_curve: list[dict[str, float]] = []

    # Coarse grid subsets of comparable budget sizes
    for b in checkpoints:
        # Subsample grid evenly up to budget b for fair comparison at same query budget
        grid_idx = np.linspace(0, len(grid_points) - 1, num=min(b, len(grid_points)), dtype=int)
        grid_sub = [grid_points[i] for i in grid_idx]
        err_grid, _ = _boundary_error(grid_sub, ref_X_norm, ref_y, bounds, tau)
        err_rand, _ = _boundary_error(random_points[:b], ref_X_norm, ref_y, bounds, tau)
        err_adap, mae_adap = _boundary_error(adaptive_points[:b], ref_X_norm, ref_y, bounds, tau)
        budget_curve.append(
            {
                "budget": float(b),
                "grid_error": err_grid,
                "random_error": err_rand,
                "adaptive_error": err_adap,
                "adaptive_prob_mae": mae_adap,
            }
        )

    budgets = np.array([row["budget"] for row in budget_curve])
    span = max(float(budgets[-1] - budgets[0]), 1.0)
    au_beqc = {
        "grid": round(float(np.trapezoid([r["grid_error"] for r in budget_curve], budgets) / span), 4),
        "random": round(float(np.trapezoid([r["random_error"] for r in budget_curve], budgets) / span), 4),
        "adaptive": round(float(np.trapezoid([r["adaptive_error"] for r in budget_curve], budgets) / span), 4),
    }

    # Summarize estimated 1D cliff along param_0 at median param_1
    gp_final = _fit_gp(np.array(X_obs), np.array(y_obs))
    line_u = np.column_stack([np.linspace(0.0, 1.0, 50), np.full(50, 0.5)])
    line_mu, _ = gp_final.predict(line_u, return_std=True)
    below = np.where(line_mu < tau)[0]
    if len(below) > 0:
        cliff_u = float(line_u[below[-1], 0])
        cliff_val = bounds[0][0] + cliff_u * (bounds[0][1] - bounds[0][0])
        cliff_summary = (
            f"Estimated {int(tau * 100)}% reliability cliff for {client.model_id} on {subtask}: "
            f"{param_names[0]} <= {cliff_val:.1f} (at mid {param_names[1]})."
        )
    else:
        cliff_summary = f"{client.model_id} remained >= {int(tau * 100)}% across tested {param_names[0]} slice."

    return BoundaryExperimentResult(
        model_id=client.model_id,
        domain=domain,
        subtask=subtask,
        param_names=param_names,
        param_bounds=bounds,
        threshold_tau=tau,
        grid_points=grid_points,
        random_points=random_points,
        adaptive_points=adaptive_points,
        budget_curve=budget_curve,
        au_beqc=au_beqc,
        discovered_cliff_summary=cliff_summary,
    )


def run_1d_monotonic_binary_search(
    client: BaseVLMClient,
    output_dir: Path,
    domain: str = "topology",
    subtask: str = "gap_vs_connected",
    fixed_param1: float = 2.0,
    tau: float = 0.80,
    max_steps: int = 6,
    n_trials_per_point: int = 3,
    seed: int = 42,
    cache: ResponseCache | None = None,
) -> dict[str, Any]:
    """1D binary search over a monotonic visual parameter (Section 6.2)."""
    work_dir = output_dir / "hunt_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    _, bounds = _domain_space(domain, subtask)
    lo, hi = bounds[0]

    acc_lo = _evaluate_param_point(client, domain, subtask, (lo, fixed_param1), n_trials_per_point, seed + 1, work_dir, cache)
    acc_hi = _evaluate_param_point(client, domain, subtask, (hi, fixed_param1), n_trials_per_point, seed + 2, work_dir, cache)
    monotonic_verified = acc_hi >= acc_lo

    trace: list[dict[str, float]] = [
        {"step": 0, "param0": lo, "accuracy": acc_lo},
        {"step": 1, "param0": hi, "accuracy": acc_hi},
    ]

    if not monotonic_verified:
        return {
            "model_id": client.model_id,
            "domain": domain,
            "subtask": subtask,
            "monotonic_verified": False,
            "reason": f"Endpoint accuracy did not increase monotonically ({acc_lo:.2f} at {lo} vs {acc_hi:.2f} at {hi}); defer to 2D GP Straddle.",
            "trace": trace,
            "estimated_threshold": None,
        }

    left, right = lo, hi
    for s in range(max_steps):
        mid = round((left + right) / 2.0, 2)
        acc_mid = _evaluate_param_point(client, domain, subtask, (mid, fixed_param1), n_trials_per_point, seed + 20 + s, work_dir, cache)
        trace.append({"step": s + 2, "param0": mid, "accuracy": acc_mid})
        if acc_mid >= tau:
            right = mid
        else:
            left = mid

    return {
        "model_id": client.model_id,
        "domain": domain,
        "subtask": subtask,
        "fixed_param1": fixed_param1,
        "tau": tau,
        "monotonic_verified": True,
        "estimated_threshold": round((left + right) / 2.0, 2),
        "queries_used": len(trace),
        "trace": trace,
    }


def evaluate_heldout_generalization(
    client: BaseVLMClient,
    exp: BoundaryExperimentResult,
    output_dir: Path,
    n_heldout: int = 12,
    n_trials_per_point: int = 2,
    seed: int = 900,
    cache: ResponseCache | None = None,
) -> dict[str, Any]:
    """Experiment 5: Evaluate GP failure-boundary predictions on unseen held-out configs."""
    work_dir = output_dir / "hunt_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    b0, b1 = exp.param_bounds[0], exp.param_bounds[1]

    X_train = np.array([
        [(p.theta[0] - b0[0]) / max(b0[1] - b0[0], 1e-9), (p.theta[1] - b1[0]) / max(b1[1] - b1[0], 1e-9)]
        for p in exp.adaptive_points
    ])
    y_train = np.array([p.accuracy for p in exp.adaptive_points])
    gp = _fit_gp(X_train, y_train)

    rng = np.random.default_rng(seed)
    seen_set = {(round(p.theta[0], 2), round(p.theta[1], 2)) for p in exp.adaptive_points}

    heldout_records: list[dict[str, Any]] = []
    attempts = 0
    while len(heldout_records) < n_heldout and attempts < n_heldout * 5:
        attempts += 1
        u = rng.uniform(0.05, 0.95, size=2)
        t0 = round(b0[0] + float(u[0]) * (b0[1] - b0[0]), 2)
        t1 = round(b1[0] + float(u[1]) * (b1[1] - b1[0]), 2)
        if exp.param_names[1] == "distractor_count":
            t1 = float(round(t1))
        if (t0, t1) in seen_set:
            continue
        seen_set.add((t0, t1))

        u_norm = np.array([[(t0 - b0[0]) / max(b0[1] - b0[0], 1e-9), (t1 - b1[0]) / max(b1[1] - b1[0], 1e-9)]])
        pred_mu, pred_std = gp.predict(u_norm, return_std=True)
        pred_acc = float(np.clip(pred_mu[0], 0.0, 1.0))
        obs_acc = _evaluate_param_point(
            client, exp.domain, exp.subtask, (t0, t1), n_trials_per_point, seed + attempts * 13, work_dir, cache
        )
        heldout_records.append(
            {
                "theta": [t0, t1],
                "predicted_acc": round(pred_acc, 4),
                "predicted_std": round(float(pred_std[0]), 4),
                "observed_acc": round(obs_acc, 4),
                "predicted_fail": pred_acc < exp.threshold_tau,
                "observed_fail": obs_acc < exp.threshold_tau,
            }
        )

    preds = np.array([r["predicted_acc"] for r in heldout_records])
    obs = np.array([r["observed_acc"] for r in heldout_records])
    pred_fail = np.array([r["predicted_fail"] for r in heldout_records])
    obs_fail = np.array([r["observed_fail"] for r in heldout_records])

    return {
        "model_id": client.model_id,
        "domain": exp.domain,
        "subtask": exp.subtask,
        "n_heldout": len(heldout_records),
        "calibration_mae": round(float(np.mean(np.abs(preds - obs))), 4),
        "brier_score": round(float(np.mean((preds - obs) ** 2)), 4),
        "failure_region_accuracy": round(float(np.mean(pred_fail == obs_fail)), 4),
        "records": heldout_records,
    }


def run_multi_seed_adaptive_benchmark(
    client: BaseVLMClient,
    output_dir: Path,
    domain: str,
    subtask: str,
    seeds: list[int] | None = None,
    tau: float = 0.80,
    max_queries: int = 24,
    n_trials_per_point: int = 2,
    grid_side: int = 6,
    error_tolerance: float = 0.12,
    cache: ResponseCache | None = None,
) -> dict[str, Any]:
    """Experiment 3: Multi-seed repeatability, AU-BEQC mean/std, and query-to-tolerance."""
    import time

    seeds = seeds or [42, 43, 44]
    runs: list[BoundaryExperimentResult] = []
    runtimes_s: list[float] = []
    shared_grid: tuple[np.ndarray, np.ndarray, list[BoundaryPoint]] | None = None

    for s in seeds:
        t0 = time.perf_counter()
        res = run_adaptive_boundary_experiment(
            client=client,
            output_dir=output_dir,
            domain=domain,
            subtask=subtask,
            tau=tau,
            max_queries=max_queries,
            n_trials_per_point=n_trials_per_point,
            grid_side=grid_side,
            seed=s,
            cache=cache,
            precomputed_grid=shared_grid,
        )
        if shared_grid is None:
            _, bounds = _domain_space(domain, subtask)
            g0 = np.linspace(0.0, 1.0, grid_side)
            g1 = np.linspace(0.0, 1.0, grid_side)
            uu, vv = np.meshgrid(g0, g1)
            ref_X_norm = np.column_stack([uu.ravel(), vv.ravel()])
            ref_y = np.array([p.accuracy for p in res.grid_points])
            shared_grid = (ref_X_norm, ref_y, res.grid_points)
        runtimes_s.append(round(time.perf_counter() - t0, 3))
        runs.append(res)

    au_summary = {}
    q_to_tol: dict[str, float | None] = {}
    for strat in ("grid", "random", "adaptive"):
        vals = [r.au_beqc[strat] for r in runs]
        au_summary[strat] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
        }
        # Average query count at which strategy first reaches <= error_tolerance
        hit_budgets = []
        err_key = f"{strat}_error"
        for r in runs:
            hit = next((row["budget"] for row in r.budget_curve if row[err_key] <= error_tolerance), None)
            if hit is not None:
                hit_budgets.append(hit)
        q_to_tol[strat] = round(float(np.mean(hit_budgets)), 1) if len(hit_budgets) == len(runs) else None

    return {
        "model_id": client.model_id,
        "domain": domain,
        "subtask": subtask,
        "seeds": seeds,
        "tau": tau,
        "error_tolerance": error_tolerance,
        "au_beqc_stats": au_summary,
        "mean_queries_to_tolerance": q_to_tol,
        "mean_runtime_sec": round(float(np.mean(runtimes_s)), 3),
        "primary_run": runs[0],
    }
