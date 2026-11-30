"""Shared compiler policies and compatibility exports of runtime execution contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_serializer, model_validator
from seldon_runtime.contracts import (  # noqa: F401 (compatibility exports)
    MAX_EVALUATION_EXAMPLES,
    QUESTION_TYPES,
    SCORE_LEVELS,
    SEMANTIC_PLAN_VERSIONS,
    TASK_METRICS,
    Binding,
    Contract,
    EvaluationCheck,
    EvaluationExample,
    EvaluationFunction,
    FunctionSpec,
    Message,
    ObjectiveCheck,
    Plan,
    Predicate,
    PredictionMapping,
    PredictionThreshold,
    Preparation,
    ReferenceBinding,
    RequestContract,
    Rubric,
    Step,
    _label_type_ok,
    _pointer_list,
    _scalar,
    bounded_schema,
    canonical,
    check_question,
    digest,
    reference,
    semantic_plan,
)

UNBOUNDED_METRICS = frozenset({"mean_absolute_error"})
# Frozen report semantics shared by private orchestration and standalone reports.
SELECTION_CONTRACT = "report-selection-v2"


class MetricConstraint(Contract):
    metric: Literal[
        "exact_match",
        "binary_f1",
        "precision",
        "recall",
        "value_weighted_recall",
        "false_positive_rate",
        "within_tolerance",
        "mean_absolute_error",
        "macro_f1",
        "set_f1",
        "field_accuracy",
        "record_f1",
        "span_f1",
    ]
    # Bounds are validated per metric range: [0, 1] for rates, >= 0 for errors.
    minimum: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    maximum: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    reference_min_ratio: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    reference_max_ratio: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check(self):
        if all(
            getattr(self, key) is None
            for key in ("minimum", "maximum", "reference_min_ratio", "reference_max_ratio")
        ):
            raise ValueError("metric_constraint_bound_required")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("invalid_metric_constraint")
        if self.metric not in UNBOUNDED_METRICS and any(
            bound is not None and bound > 1 for bound in (self.minimum, self.maximum)
        ):
            raise ValueError("metric_constraint_out_of_range")
        return self


class Policy(Contract):
    quality: float | None = Field(default=0.95, ge=0, le=1)
    max_cost_per_1000: float | None = Field(default=None, gt=0)
    max_p95_ms: float | None = Field(default=None, gt=0)
    max_cost_ratio: float | None = Field(default=0.7, gt=0, le=1)
    max_latency_ratio: float | None = Field(default=1.1, gt=0)
    objective: Literal["cost", "latency", "quality"] = "cost"
    acceptance: Literal["point", "confidence"] = "point"
    gepa: bool = False
    metric_constraints: list[MetricConstraint] = Field(default_factory=list, max_length=16)

    @model_serializer(mode="wrap")
    def compatible_dump(self, handler):
        value = handler(self)
        if "metric_constraints" not in self.model_fields_set:
            value.pop("metric_constraints", None)
        return value


class SearchPreferences(Policy):
    """New report requests have no implicit acceptance thresholds."""

    quality: float | None = Field(default=None, ge=0, le=1)
    max_cost_ratio: float | None = Field(default=None, gt=0, le=1)
    max_latency_ratio: float | None = Field(default=None, gt=0)
