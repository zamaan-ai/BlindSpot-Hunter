"""Unified CLI for BlindSpot Hunter (Experiments 1-5 + Perceptual Robustness Atlas)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from blindspot_hunter.adaptive_search import (
    evaluate_heldout_generalization,
    run_1d_monotonic_binary_search,
    run_multi_seed_adaptive_benchmark,
)
from blindspot_hunter.atlas import generate_html_atlas
from blindspot_hunter.cache import ResponseCache
from blindspot_hunter.evidence import evaluate_evidence_task, summarize_evidence_records
from blindspot_hunter.interventions import generate_dataset
from blindspot_hunter.metrics import evaluate_families, summarize_all_scopes
from blindspot_hunter.models import build_vlm_client, evaluate_task_with_cache
from blindspot_hunter.pilot import run_real_world_pilot
from blindspot_hunter.schemas import InterventionFamily, ModelPrediction


def _evaluate_with_repeats(
    clients: list[Any],
    families: list[InterventionFamily],
    cache: ResponseCache,
    repeats: int = 1,
) -> tuple[list[ModelPrediction], dict[str, Any]]:
    """Evaluate all families with optional repeated trials to measure response stability."""
    primary_preds: list[ModelPrediction] = []
    repeat_consistency: dict[str, list[bool]] = {}

    for client in clients:
        work_items = []
        for fam in families:
            for task in (fam.baseline, fam.meaningful, fam.nuisance):
                for r in range(repeats):
                    work_items.append((fam.family_id, task, r, 0.0 if r == 0 else 0.2))

        max_workers = int(os.environ.get("BLINDSPOT_CONCURRENCY", "1"))
        if client.is_simulated or len(work_items) <= 1 or max_workers <= 1:
            preds = [evaluate_task_with_cache(client, t, cache=cache, temperature=temp) for _, t, _, temp in work_items]
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                preds = list(
                    pool.map(
                        lambda item: evaluate_task_with_cache(client, item[1], cache=cache, temperature=item[3]),
                        work_items,
                    )
                )

        by_task_answers: dict[str, list[str]] = {}
        for (_, task, r, _), pred in zip(work_items, preds):
            if r == 0:
                primary_preds.append(pred)
            by_task_answers.setdefault(task.task_id, []).append(pred.parsed_answer)
        repeat_consistency[client.model_id] = [len(set(ans)) == 1 for ans in by_task_answers.values()]

    stability_summary = {
        m: {
            "repeats": repeats,
            "exact_repeat_agreement": round(sum(flags) / max(len(flags), 1), 4),
        }
        for m, flags in repeat_consistency.items()
    }
    return primary_preds, stability_summary


def run_all_pipeline(
    output_dir: Path,
    models: list[str],
    families_per_subtask: int = 4,
    hunt_queries: int = 24,
    hunt_seeds: list[int] | None = None,
    eval_repeats: int = 2,
    grid_side: int = 6,
    n_trials_per_point: int = 2,
    n_heldout: int = 12,
    live_budget: bool = False,
    keep_hunt_tmp: bool = False,
    seed: int = 42,
) -> Path:
    """Execute full reproducible Experiments 1-5 and build the Perceptual Robustness Atlas."""
    if live_budget:
        families_per_subtask = 4
        hunt_queries = 18
        hunt_seeds = [seed, seed + 1]
        eval_repeats = 1
        grid_side = 5
        n_trials_per_point = 1
        n_heldout = 8

    output_dir.mkdir(parents=True, exist_ok=True)
    hunt_seeds = hunt_seeds or [42, 43, 44]
    cache = ResponseCache(output_dir / "vlm_cache.sqlite")

    print(f"[Exp 1] Generating & validating causal intervention families (seed={seed})...")
    ds = generate_dataset(output_dir, families_per_subtask=families_per_subtask, base_seed=seed)
    families: list[InterventionFamily] = ds["accepted_families"]
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "total_generated": ds["total_generated"],
                "accepted_count": len(families),
                "rejected_candidates": ds["rejected_candidates"],
                "acceptance_rate": ds["acceptance_rate"],
                "diversity_audit": ds["diversity_audit"],
                "families": [f.model_dump(mode="json") for f in families],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"        Accepted {len(families)} families ({len(families)*3} tasks), "
        f"rejected {len(ds['rejected_candidates'])}, unique_images={ds['diversity_audit']['unique_image_ratio']*100:.0f}%."
    )

    print(f"[Exp 2] Evaluating causal triplets ({eval_repeats}x repeat check) for: {', '.join(models)}...")
    clients = [build_vlm_client(m) for m in models]
    predictions, repeat_stability = _evaluate_with_repeats(clients, families, cache=cache, repeats=eval_repeats)
    evals = evaluate_families(predictions, families)
    summaries = summarize_all_scopes(evals)
    (output_dir / "causal_eval_results.json").write_text(
        json.dumps(
            {
                "repeat_stability": repeat_stability,
                "summaries": [s.model_dump(mode="json") for s in summaries],
                "family_evaluations": [e.model_dump(mode="json") for e in evals],
                "predictions": [p.model_dump(mode="json") for p in predictions],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[Exp 3] Running Multi-Seed Adaptive GP Straddle Search (seeds={hunt_seeds}) across Topology & Charts...")
    boundary_exps = []
    multi_seed_summaries = []
    binary_1d_results = []
    heldout_results = []

    hunt_targets = [("topology", "gap_vs_connected"), ("charts", "close_bars")]
    for client in clients:
        b1d = run_1d_monotonic_binary_search(
            client=client,
            output_dir=output_dir,
            domain="topology",
            subtask="gap_vs_connected",
            fixed_param1=2.0,
            tau=0.80,
            n_trials_per_point=n_trials_per_point,
            seed=seed,
            cache=cache,
        )
        binary_1d_results.append(b1d)

        for dom, sub in hunt_targets:
            ms = run_multi_seed_adaptive_benchmark(
                client=client,
                output_dir=output_dir,
                domain=dom,
                subtask=sub,
                seeds=hunt_seeds,
                tau=0.80,
                max_queries=hunt_queries,
                n_trials_per_point=n_trials_per_point,
                grid_side=grid_side,
                cache=cache,
            )
            primary_exp = ms.pop("primary_run")
            boundary_exps.append(primary_exp)
            multi_seed_summaries.append(ms)

            # Experiment 5: Held-out generalization from adaptive GP boundary
            ho = evaluate_heldout_generalization(
                client=client,
                exp=primary_exp,
                output_dir=output_dir,
                n_heldout=n_heldout,
                n_trials_per_point=n_trials_per_point,
                seed=seed + 700,
                cache=cache,
            )
            heldout_results.append(ho)
            print(
                f"        {client.model_id} [{dom}/{sub}] AU-BEQC(mean±std): "
                f"Adaptive={ms['au_beqc_stats']['adaptive']['mean']:.3f}±{ms['au_beqc_stats']['adaptive']['std']:.3f} "
                f"vs Grid={ms['au_beqc_stats']['grid']['mean']:.3f} | "
                f"Held-out region acc={ho['failure_region_accuracy']*100:.0f}%"
            )

    (output_dir / "boundary_experiments.json").write_text(
        json.dumps(
            {
                "multi_seed_summaries": multi_seed_summaries,
                "binary_search_1d": binary_1d_results,
                "primary_runs": [e.model_dump(mode="json") for e in boundary_exps],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "heldout_generalization.json").write_text(json.dumps(heldout_results, indent=2), encoding="utf-8")

    print("[Exp 4] Running Real-World 15-Chart CC-BY Pilot...")
    pilot_report = run_real_world_pilot(
        Path("data/real_pilot/manifest.json"),
        clients,
        cache=cache,
        synthetic_summaries=summaries,
    )
    (output_dir / "pilot_report.json").write_text(json.dumps(pilot_report, indent=2), encoding="utf-8")
    print(f"        Pilot status={pilot_report['status']}, evaluated_charts={pilot_report['evaluated_charts']}")

    print("[Atlas] Building Perceptual Robustness Atlas (HTML + PNGs)...")
    atlas_path = generate_html_atlas(
        output_dir=output_dir,
        dataset_report=ds,
        families=families,
        predictions=predictions,
        summaries=summaries,
        boundary_exps=boundary_exps,
        pilot_report=pilot_report,
        multi_seed_summaries=multi_seed_summaries,
        binary_1d_results=binary_1d_results,
        heldout_results=heldout_results,
        repeat_stability=repeat_stability,
    )
    print(f"Done! Open Atlas report: {atlas_path}")
    if not keep_hunt_tmp:
        shutil.rmtree(output_dir / "hunt_tmp", ignore_errors=True)
    return atlas_path


def main() -> None:
    parser = argparse.ArgumentParser(prog="blindspot", description="BlindSpot Hunter Visual Task Factory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen_p = sub.add_parser("generate", help="Generate & validate synthetic causal families (Exp 1)")
    gen_p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    gen_p.add_argument("--families-per-subtask", type=int, default=4)
    gen_p.add_argument("--seed", type=int, default=42)

    pilot_p = sub.add_parser("pilot", help="Run Real-World 15-Chart CC-BY Pilot (Exp 4)")
    pilot_p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    pilot_p.add_argument("--models", nargs="+", default=["sim-prior-heavy", "sim-high-res"])
    pilot_p.add_argument("--manifest", type=Path, default=Path("data/real_pilot/manifest.json"))

    ev_p = sub.add_parser("evidence", help="Run Visual Evidence Verification & Confidence Calibration (EVS/EAS/ECE)")
    ev_p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    ev_p.add_argument("--models", nargs="+", default=["sim-prior-heavy", "sim-high-res"])
    ev_p.add_argument("--families-per-subtask", type=int, default=1)
    ev_p.add_argument("--seed", type=int, default=77)

    run_p = sub.add_parser("run-all", help="Run full Experiments 1-5 and build Robustness Atlas")
    run_p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    run_p.add_argument("--models", nargs="+", default=["sim-prior-heavy", "sim-high-res"])
    run_p.add_argument("--families-per-subtask", type=int, default=4)
    run_p.add_argument("--hunt-queries", type=int, default=24)
    run_p.add_argument("--hunt-seeds", nargs="+", type=int, default=[42, 43, 44])
    run_p.add_argument("--eval-repeats", type=int, default=2)
    run_p.add_argument("--live-budget", action="store_true", help="Lean query budget preset (~120 calls/model) for live VLM API keys")
    run_p.add_argument("--keep-hunt-tmp", action="store_true", help="Keep temporary boundary search PNGs")
    run_p.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "generate":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        ds = generate_dataset(args.output_dir, families_per_subtask=args.families_per_subtask, base_seed=args.seed)
        print(f"Accepted {len(ds['accepted_families'])} families, rejected {len(ds['rejected_candidates'])} invalid.")
    elif args.cmd == "pilot":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cache = ResponseCache(args.output_dir / "vlm_cache.sqlite")
        clients = [build_vlm_client(m) for m in args.models]
        rep = run_real_world_pilot(args.manifest, clients, cache=cache)
        (args.output_dir / "pilot_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"Pilot status={rep['status']}, evaluated_charts={rep['evaluated_charts']}")
    elif args.cmd == "evidence":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        ev_dir = args.output_dir / "evidence_tmp"
        suite = generate_dataset(
            output_dir=ev_dir,
            families_per_subtask=args.families_per_subtask,
            base_seed=args.seed,
        )
        accepted = suite["accepted_families"]
        tasks = [t for fam in accepted for t in (fam.baseline, fam.meaningful, fam.nuisance)]
        cache = ResponseCache(args.output_dir / "vlm_cache.sqlite")
        all_records = []
        summaries = []
        for m in args.models:
            client = build_vlm_client(m)
            recs = [evaluate_evidence_task(client, t, cache=cache) for t in tasks]
            all_records.extend(recs)
            summaries.append(summarize_evidence_records(recs, client.model_id).model_dump(mode="json"))
        report = {
            "n_families": len(accepted),
            "n_tasks_per_model": len(tasks),
            "summaries": summaries,
            "records": [r.model_dump(mode="json") for r in all_records],
        }
        out_path = args.output_dir / "evidence_calibration.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        shutil.rmtree(ev_dir, ignore_errors=True)
        print(f"Saved evidence & calibration report to {out_path} ({len(summaries)} models)")
    elif args.cmd == "run-all":
        run_all_pipeline(
            output_dir=args.output_dir,
            models=args.models,
            families_per_subtask=args.families_per_subtask,
            hunt_queries=args.hunt_queries,
            hunt_seeds=args.hunt_seeds,
            eval_repeats=args.eval_repeats,
            live_budget=args.live_budget,
            keep_hunt_tmp=args.keep_hunt_tmp,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
