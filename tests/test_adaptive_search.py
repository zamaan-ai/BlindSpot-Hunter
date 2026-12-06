"""Tests for Adaptive GP Straddle Search, 1D Binary Search, Multi-Seed Exp 3, Exp 5 & 15-Chart Pilot."""

from pathlib import Path

from blindspot_hunter.adaptive_search import (
    evaluate_heldout_generalization,
    run_1d_monotonic_binary_search,
    run_adaptive_boundary_experiment,
    run_multi_seed_adaptive_benchmark,
)
from blindspot_hunter.models import CalibratedSimulatedVLMClient
from blindspot_hunter.pilot import run_real_world_pilot


def test_adaptive_1d_multiseed_and_heldout(tmp_path: Path) -> None:
    client = CalibratedSimulatedVLMClient(profile="sim-prior-heavy")
    res = run_adaptive_boundary_experiment(
        client=client,
        output_dir=tmp_path,
        domain="topology",
        subtask="gap_vs_connected",
        tau=0.80,
        max_queries=14,
        n_trials_per_point=2,
        grid_side=4,
        seed=42,
    )
    assert len(res.grid_points) == 16
    assert len(res.adaptive_points) == 14
    assert "adaptive" in res.au_beqc

    # 1D monotonic binary search
    b1d = run_1d_monotonic_binary_search(client, tmp_path, max_steps=3, n_trials_per_point=2)
    assert "monotonic_verified" in b1d

    # Multi-seed Exp 3
    ms = run_multi_seed_adaptive_benchmark(
        client, tmp_path, domain="charts", subtask="close_bars", seeds=[42, 43], max_queries=12, grid_side=4
    )
    assert len(ms["seeds"]) == 2
    assert "adaptive" in ms["au_beqc_stats"]

    # Held-out Exp 5
    ho = evaluate_heldout_generalization(client, res, tmp_path, n_heldout=6, n_trials_per_point=2)
    assert ho["n_heldout"] == 6
    assert 0.0 <= ho["failure_region_accuracy"] <= 1.0


def test_real_world_15_chart_pilot() -> None:
    manifest_path = Path("data/real_pilot/manifest.json")
    assert manifest_path.exists()
    clients = [CalibratedSimulatedVLMClient("sim-prior-heavy"), CalibratedSimulatedVLMClient("sim-high-res")]
    report = run_real_world_pilot(manifest_path, clients)
    assert report["status"] == "evaluated"
    assert report["evaluated_charts"] == 15
    assert len(report["model_summaries"]) == 2


def test_live_budget_cleans_hunt_tmp(tmp_path: Path) -> None:
    from blindspot_hunter.cli import run_all_pipeline

    atlas = run_all_pipeline(
        output_dir=tmp_path,
        models=["sim-prior-heavy"],
        live_budget=True,
        seed=42,
    )
    assert atlas.exists()
    assert not (tmp_path / "hunt_tmp").exists()
