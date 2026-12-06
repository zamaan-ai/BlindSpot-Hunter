"""Core data schemas for BlindSpot Hunter."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class Domain(str, Enum):
    TOPOLOGY = "topology"
    CHARTS = "charts"


class ConditionRole(str, Enum):
    BASELINE = "baseline"        # Condition A
    MEANINGFUL = "meaningful"    # Condition B (ground-truth answer MUST change)
    NUISANCE = "nuisance"        # Condition C (ground-truth answer MUST stay identical)


class FailureCategory(str, Enum):
    NONE = "none"
    TOPOLOGY_CONNECTIVITY = "topology_connectivity_failure"
    INTERSECTION_CONFUSION = "intersection_confusion"
    ENCLOSURE_FAILURE = "enclosure_failure"
    CHART_LEGEND_ASSOCIATION = "chart_legend_association_failure"
    AXIS_INTERPRETATION = "axis_interpretation_failure"
    BAR_COMPARISON_FAILURE = "bar_comparison_failure"
    NUISANCE_SENSITIVITY = "nuisance_sensitivity"
    PRIOR_BIAS = "prior_bias_hallucination"
    PARSE_ERROR = "output_parse_error"


class TaskSpec(BaseModel):
    """Single deterministic visual task specification with independent ground truth."""

    task_id: str
    family_id: str
    domain: Domain
    subtask: str  # e.g. "gap_vs_connected", "intersection_vs_nearmiss", "legend_swap", "truncated_axis"
    condition: ConditionRole
    seed: int
    params: dict[str, Any]
    question: str
    answer_choices: list[str]
    ground_truth: str
    image_path: str
    image_sha256: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ValidationReport(BaseModel):
    """Independent quality and validity check result for a generated task."""

    task_id: str
    passed: bool
    checks: dict[str, bool]
    rejection_reasons: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)


class InterventionFamily(BaseModel):
    """Causal triplet (A: Baseline, B: Meaningful, C: Nuisance) sharing a base seed."""

    family_id: str
    domain: Domain
    subtask: str
    baseline: TaskSpec
    meaningful: TaskSpec
    nuisance: TaskSpec
    intervention_valid: bool = True
    validation_notes: list[str] = Field(default_factory=list)


class ModelPrediction(BaseModel):
    """Standardized VLM evaluation record for one TaskSpec."""

    task_id: str
    family_id: str
    model_id: str
    condition: ConditionRole
    domain: Domain
    subtask: str
    raw_response: str
    parsed_answer: str
    ground_truth: str
    is_correct: bool
    latency_ms: float = 0.0
    cached: bool = False
    error: str | None = None


class FamilyEvaluation(BaseModel):
    """Causal scoring for one (A, B, C) intervention family."""

    family_id: str
    model_id: str
    domain: Domain
    subtask: str
    a_correct: bool
    b_correct: bool
    c_correct: bool
    # Strictly defined, non-redundant metrics:
    # TCS = 2-condition counterfactual pair (A & B)
    # CPR = 3-condition full causal triplet (A & B & C)
    tcs_pass: bool
    cpr_pass: bool
    prior_bias_detected: bool  # True when Baseline A is correct but Meaningful B fails
    nuisance_drift_detected: bool  # True when Baseline A is correct but Nuisance C fails
    failure_categories: list[FailureCategory] = Field(default_factory=list)


class DomainMetrics(BaseModel):
    """Aggregated statistical report with Wilson 95% confidence intervals."""

    model_id: str
    scope: str  # "overall", domain name, or subtask name
    n_families: int
    n_queries: int
    baseline_acc: float
    intervention_sensitivity: float  # IS: accuracy on Condition B
    nuisance_invariance: float       # NI: accuracy on Condition C
    twin_consistency_score: float    # TCS: P(A & B both correct)
    causal_perception_reliability: float  # CPR: P(A & B & C all correct)
    prior_bias_rate: float
    cpr_ci95: tuple[float, float]
    is_ci95: tuple[float, float]
    ni_ci95: tuple[float, float]
    failure_taxonomy_counts: dict[str, int] = Field(default_factory=dict)


class BoundaryPoint(BaseModel):
    """One evaluated point in the continuous/discrete visual parameter space."""

    theta: list[float]
    accuracy: float
    n_trials: int
    strategy: Literal["grid", "random", "adaptive"]
    step_idx: int


class BoundaryExperimentResult(BaseModel):
    """Comparison of Grid vs Random vs Adaptive Straddle search."""

    model_id: str
    domain: str
    subtask: str
    param_names: list[str]
    param_bounds: list[tuple[float, float]]
    threshold_tau: float
    grid_points: list[BoundaryPoint]
    random_points: list[BoundaryPoint]
    adaptive_points: list[BoundaryPoint]
    budget_curve: list[dict[str, float]]  # query_budget -> error for each strategy
    au_beqc: dict[str, float]  # Area Under Boundary-Error-vs-Query Curve
    discovered_cliff_summary: str
