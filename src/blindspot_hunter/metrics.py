"""Causal Evaluation Metrics, Wilson 95% CIs, and Failure Fingerprint Taxonomy."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from blindspot_hunter.schemas import (
    ConditionRole,
    DomainMetrics,
    FailureCategory,
    FamilyEvaluation,
    InterventionFamily,
    ModelPrediction,
)


def wilson_ci95(successes: int, total: int) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for binomial proportions."""
    if total == 0:
        return (0.0, 0.0)
    z = 1.96
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def _classify_failures(
    family: InterventionFamily,
    a_ok: bool,
    b_ok: bool,
    c_ok: bool,
    preds_by_cond: dict[ConditionRole, ModelPrediction],
) -> list[FailureCategory]:
    cats: list[FailureCategory] = []
    if any(p.parsed_answer == "PARSE_ERROR" for p in preds_by_cond.values()):
        cats.append(FailureCategory.PARSE_ERROR)

    if a_ok and not b_ok:
        cats.append(FailureCategory.PRIOR_BIAS)
    if a_ok and not c_ok:
        cats.append(FailureCategory.NUISANCE_SENSITIVITY)

    if not a_ok or not b_ok:
        sub = family.subtask
        if sub == "gap_vs_connected":
            cats.append(FailureCategory.TOPOLOGY_CONNECTIVITY)
        elif sub == "intersection_vs_nearmiss":
            cats.append(FailureCategory.INTERSECTION_CONFUSION)
        elif sub == "enclosure_check":
            cats.append(FailureCategory.ENCLOSURE_FAILURE)
        elif sub == "legend_swap":
            cats.append(FailureCategory.CHART_LEGEND_ASSOCIATION)
        elif sub == "truncated_axis":
            cats.append(FailureCategory.AXIS_INTERPRETATION)
        elif sub == "close_bars":
            cats.append(FailureCategory.BAR_COMPARISON_FAILURE)

    return cats if cats else [FailureCategory.NONE]


def evaluate_families(
    predictions: list[ModelPrediction],
    families: list[InterventionFamily],
) -> list[FamilyEvaluation]:
    """Score each (Baseline A, Meaningful B, Nuisance C) causal triplet per model."""
    by_model_fam: dict[tuple[str, str], dict[ConditionRole, ModelPrediction]] = defaultdict(dict)
    for pred in predictions:
        by_model_fam[(pred.model_id, pred.family_id)][pred.condition] = pred

    fam_map = {f.family_id: f for f in families}
    evals: list[FamilyEvaluation] = []

    for (model_id, family_id), cond_map in sorted(by_model_fam.items()):
        if not all(c in cond_map for c in (ConditionRole.BASELINE, ConditionRole.MEANINGFUL, ConditionRole.NUISANCE)):
            continue
        fam = fam_map[family_id]
        a_ok = cond_map[ConditionRole.BASELINE].is_correct
        b_ok = cond_map[ConditionRole.MEANINGFUL].is_correct
        c_ok = cond_map[ConditionRole.NUISANCE].is_correct

        # Strictly distinct definitions:
        # TCS = 2-condition counterfactual pair (A & B)
        # CPR = 3-condition full causal triplet (A & B & C)
        tcs_pass = a_ok and b_ok
        cpr_pass = a_ok and b_ok and c_ok

        evals.append(
            FamilyEvaluation(
                family_id=family_id,
                model_id=model_id,
                domain=fam.domain,
                subtask=fam.subtask,
                a_correct=a_ok,
                b_correct=b_ok,
                c_correct=c_ok,
                tcs_pass=tcs_pass,
                cpr_pass=cpr_pass,
                prior_bias_detected=(a_ok and not b_ok),
                nuisance_drift_detected=(a_ok and not c_ok),
                failure_categories=_classify_failures(fam, a_ok, b_ok, c_ok, cond_map),
            )
        )
    return evals


def aggregate_metrics(evals: list[FamilyEvaluation], model_id: str, scope: str) -> DomainMetrics:
    """Aggregate CPR, IS, NI, TCS, Prior Bias Rate, and 95% Wilson CIs."""
    n = len(evals)
    if n == 0:
        return DomainMetrics(
            model_id=model_id,
            scope=scope,
            n_families=0,
            n_queries=0,
            baseline_acc=0.0,
            intervention_sensitivity=0.0,
            nuisance_invariance=0.0,
            twin_consistency_score=0.0,
            causal_perception_reliability=0.0,
            prior_bias_rate=0.0,
            cpr_ci95=(0.0, 0.0),
            is_ci95=(0.0, 0.0),
            ni_ci95=(0.0, 0.0),
        )

    a_cnt = sum(1 for e in evals if e.a_correct)
    b_cnt = sum(1 for e in evals if e.b_correct)
    c_cnt = sum(1 for e in evals if e.c_correct)
    tcs_cnt = sum(1 for e in evals if e.tcs_pass)
    cpr_cnt = sum(1 for e in evals if e.cpr_pass)
    pb_cnt = sum(1 for e in evals if e.prior_bias_detected)

    tax: Counter[str] = Counter()
    for e in evals:
        for cat in e.failure_categories:
            if cat != FailureCategory.NONE:
                tax[cat.value] += 1

    return DomainMetrics(
        model_id=model_id,
        scope=scope,
        n_families=n,
        n_queries=n * 3,
        baseline_acc=round(a_cnt / n, 4),
        intervention_sensitivity=round(b_cnt / n, 4),
        nuisance_invariance=round(c_cnt / n, 4),
        twin_consistency_score=round(tcs_cnt / n, 4),
        causal_perception_reliability=round(cpr_cnt / n, 4),
        prior_bias_rate=round(pb_cnt / n, 4),
        cpr_ci95=wilson_ci95(cpr_cnt, n),
        is_ci95=wilson_ci95(b_cnt, n),
        ni_ci95=wilson_ci95(c_cnt, n),
        failure_taxonomy_counts=dict(tax),
    )


def summarize_all_scopes(evals: list[FamilyEvaluation]) -> list[DomainMetrics]:
    """Compute metrics overall, per domain, and per subtask for every evaluated model."""
    models = sorted({e.model_id for e in evals})
    summaries: list[DomainMetrics] = []
    for m in models:
        m_evals = [e for e in evals if e.model_id == m]
        summaries.append(aggregate_metrics(m_evals, m, "overall"))
        for dom in sorted({e.domain.value for e in m_evals}):
            summaries.append(aggregate_metrics([e for e in m_evals if e.domain.value == dom], m, dom))
        for sub in sorted({e.subtask for e in m_evals}):
            summaries.append(aggregate_metrics([e for e in m_evals if e.subtask == sub], m, sub))
    return summaries
