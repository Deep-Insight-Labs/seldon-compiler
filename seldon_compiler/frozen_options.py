"""Frozen production compiler options; readers never consult deployment settings.

Private adapters retain creation policy, research marker interpretation and historical
reader-capability overrides. Missing fields preserve their recorded legacy behavior.
"""

from __future__ import annotations

from seldon_runtime.contract_versions import (
    CONDITIONAL_CONTRACT,
    CONTEXT_CHUNKING_CONTRACT,
    CORRECTNESS_REPAIR_CONTRACT,
    EVALUATION_FIDELITY_CONTRACT,
    INSTRUCTION_ENVELOPE_CONTRACT,
    SPAN_GROUNDING_CONTRACT,
)

from .contracts import SELECTION_CONTRACT
from .planning import MAX_OPTIMIZER_SEED, SEED

OPTIMIZER_CONTRACT_VERSION = "optimizer-correctness-v1"
# v2 adds exact input identity, labeled-example roles, failure-aware report metrics
# and rotated timing order. Created only while the workload-fidelity flag is on.
WORKLOAD_FIDELITY_CONTRACT = "optimizer-correctness-v2"
TASK_METRICS_CONTRACT = "optimizer-correctness-v4"
SUPPORTED_CONTRACTS = frozenset(
    {
        OPTIMIZER_CONTRACT_VERSION,
        WORKLOAD_FIDELITY_CONTRACT,
        CONTEXT_CHUNKING_CONTRACT,
        TASK_METRICS_CONTRACT,
        CONDITIONAL_CONTRACT,
        EVALUATION_FIDELITY_CONTRACT,
        SPAN_GROUNDING_CONTRACT,
        CORRECTNESS_REPAIR_CONTRACT,
    }
)
EVALUATION_SEMANTICS_V1 = "evaluation-semantics-v1"
EVALUATION_SEMANTICS_V2 = "evaluation-semantics-v2"
EVALUATION_SEMANTICS_V3 = "evaluation-semantics-v3"
# Report selection integrity (ordering, quality labels, cost over every attempt,
# primary-path quality, role-matched evidence, stratified roles and intervals).
# Frozen per run at creation; runs without it keep their recorded semantics.
# SELECTION_CONTRACT is owned by the shared compiler; old imports remain valid.
# Typed, support-checked and statistically qualified conditional candidates.
CONDITIONAL_GENERATION_CONTRACT = "conditional-generation-v2"
# Metric constraints met only on their one-sided 95% group-bootstrap bound, and
# feedback parents that confidently violate one excluded (R6b root cause: point
# FPR on 160 development negatives under-predicted confirmation FPR). v6 only.
CONSTRAINT_BOUNDS_CONTRACT = "constraint-bounds-v1"
SELECTION_UNCERTAINTY_CONTRACT = "selection-uncertainty-v1"
CONSTRAINT_GUIDED_FEEDBACK_CONTRACT = "constraint-guided-feedback-v1"
# Reader-only until the paired pre-enable experiment admits production scope.
CONSTRAINT_GUIDED_FEEDBACK_V2 = "constraint-guided-feedback-v2"
# Feedback envelope states the step-reference syntax and dropped proposals are
# reported as ``rejected`` search events. Frozen at creation; earlier runs replay
# the recorded envelope byte for byte.
FEEDBACK_PROPOSAL_V2 = "feedback-proposal-v2"
# v3 also supplies the component registry to feedback proposals and their priced bounds.
FEEDBACK_PROPOSAL_CONTRACT = "feedback-proposal-v3"
# Structural proposer states the plan contract, normalizes version/bindings and keeps
# kernel steps in repair. Frozen at creation.
STRUCTURAL_PROPOSAL_V2 = "structural-proposal-v2"
# v3 adds the strict structured-output check on proposed llm stage schemas: a missing
# object ``type`` is filled in, other violations reject the proposal before any spend
# (research A17: 200 of 200 calls failed with ``invalid_request``).
STRUCTURAL_PROPOSAL_V3 = "structural-proposal-v3"
STRUCTURAL_PROPOSAL_V4 = "structural-proposal-v4"
STRUCTURAL_PROPOSAL_CONTRACT = STRUCTURAL_PROPOSAL_V3
# Span recipes emit a drop-unaligned twin of each quote -> align program and accept up
# to 128 labels for the LLM quote variant (research A11/A17). Frozen at creation.
SPAN_RECIPES_CONTRACT = "span-recipes-v2"
SPAN_HINT_RECIPES_CONTRACT = "span-recipes-v3"
# Measured-cost feedback admission (informed-optimizer amendment 4, promoted).
# The static pre-check priced every feedback parent at the output-token ceiling
# plus fallback on every row (about $58 per TAT-QA Luna parent against about $0.16
# measured), so feedback stopped on ``insufficient_money`` at ordinary caps, and a
# failed later proposal call discarded children already measured. Frozen at
# creation; runs without it keep the static bound and the old failure path.
FEEDBACK_ADMISSION_CONTRACT = "feedback-admission-v1"
FEEDBACK_ADMISSION_PRICING = "measured-reference-bound-v1"
FEEDBACK_ADMISSION_CAP_FRACTION = 0.3
# Primitive entries with semantic contracts (description, per-mode config, inputs,
# outputs, failures, priced request cost). ``semantic-components-v4`` is the
# capability-run registry, so this version skips to v5.
PRIMITIVE_REGISTRY_CONTRACT = "semantic-components-v5"
# Narrow constraint-guided feedback may insert or substitute one primitive step.
FEEDBACK_SCOPE_CONTRACT = "instructions-or-primitive-v1"
FEEDBACK_ADMISSION = {
    "version": FEEDBACK_ADMISSION_CONTRACT,
    "pricing": FEEDBACK_ADMISSION_PRICING,
    "cap_fraction": FEEDBACK_ADMISSION_CAP_FRACTION,
    "proposal_notice": "executable-proposals-v1",
    "registry": PRIMITIVE_REGISTRY_CONTRACT,
    "feedback_scope": FEEDBACK_SCOPE_CONTRACT,
}
# v2 changes planner context/edit validity, not the measured admission budget policy.
SPECIALIST_FEEDBACK_ADMISSION = {
    **FEEDBACK_ADMISSION,
    "version": "feedback-admission-v2",
    "registry": "semantic-components-v6",
}
REPORT_DATASET_LAYOUT = "report-dataset-v1"
LEGACY_DATASET_LAYOUT = "protocol-dataset-v1"


RECALL_OBJECTIVES = frozenset({"value_weighted_recall", "recall"})
EVALUATION_V2_METRICS = frozenset(
    {
        "within_tolerance",
        "mean_absolute_error",
        "macro_f1",
        "set_f1",
        "field_accuracy",
        "record_f1",
        "span_f1",
    }
)


def optimizer_contract(row) -> str | None:
    """Return the run's frozen contract; unknown versions fail before any dispatch."""
    from .input_admission import validate_policy as validate_input_policy
    from .task_proof import validate_policy

    validate_policy((row.get("budgets") or {}).get("task_proof_policy"))
    validate_input_policy((row.get("budgets") or {}).get("input_admission_policy"))
    reference_program_registry(row)
    value = (row.get("budgets") or {}).get("optimizer_contract_version")
    if value is None:
        return None
    if value not in SUPPORTED_CONTRACTS:
        raise ValueError("optimizer_contract_unsupported")
    return value


def validate_optimizer_seed(value) -> int:
    if type(value) is not int or not 0 <= value <= MAX_OPTIMIZER_SEED:
        raise ValueError("optimizer_seed_invalid")
    return value


def optimizer_seed(row) -> int:
    """Return the run's frozen search seed; older runs keep the historical default."""
    budgets = row.get("budgets") or {}
    contract = budgets.get("optimizer_contract") or {}
    return validate_optimizer_seed(budgets.get("optimizer_seed", contract.get("seed", SEED)))


def is_workload_fidelity(row) -> bool:
    """Whether the run froze v2 measurement semantics. v3 includes them."""
    return optimizer_contract(row) in {
        WORKLOAD_FIDELITY_CONTRACT,
        CONTEXT_CHUNKING_CONTRACT,
        TASK_METRICS_CONTRACT,
        CONDITIONAL_CONTRACT,
        EVALUATION_FIDELITY_CONTRACT,
        SPAN_GROUNDING_CONTRACT,
        CORRECTNESS_REPAIR_CONTRACT,
    }


def is_context_chunking(row) -> bool:
    """Whether the run may build and serve chunked function-plan-v4 programs."""
    return optimizer_contract(row) in {
        CONTEXT_CHUNKING_CONTRACT,
        TASK_METRICS_CONTRACT,
        CONDITIONAL_CONTRACT,
        EVALUATION_FIDELITY_CONTRACT,
        SPAN_GROUNDING_CONTRACT,
        CORRECTNESS_REPAIR_CONTRACT,
    }


def is_task_metrics(row) -> bool:
    return optimizer_contract(row) in {
        TASK_METRICS_CONTRACT,
        CONDITIONAL_CONTRACT,
        EVALUATION_FIDELITY_CONTRACT,
        SPAN_GROUNDING_CONTRACT,
        CORRECTNESS_REPAIR_CONTRACT,
    } and row.get("budgets", {}).get("task_metrics_enabled", True)


def is_conditional_workflows(row) -> bool:
    contract = optimizer_contract(row)
    if contract in {
        EVALUATION_FIDELITY_CONTRACT,
        SPAN_GROUNDING_CONTRACT,
        CORRECTNESS_REPAIR_CONTRACT,
    }:
        return bool(row.get("budgets", {}).get("conditional_workflows_enabled", False))
    return contract == CONDITIONAL_CONTRACT


def is_evaluation_fidelity(row) -> bool:
    """Whether the run froze value-based evaluation semantics (v6 and later)."""
    return evaluation_semantics(row) in {EVALUATION_SEMANTICS_V2, EVALUATION_SEMANTICS_V3}


def evaluation_semantics(row) -> str:
    """Frozen evaluation semantics; a v5 worker never sees v2 (it lacks v6)."""
    budgets = row.get("budgets") or {}
    if optimizer_contract(row) not in {
        EVALUATION_FIDELITY_CONTRACT,
        SPAN_GROUNDING_CONTRACT,
        CORRECTNESS_REPAIR_CONTRACT,
    }:
        return EVALUATION_SEMANTICS_V1
    if optimizer_contract(row) == CORRECTNESS_REPAIR_CONTRACT:
        value = budgets.get("evaluation_semantics")
        if value != EVALUATION_SEMANTICS_V3:
            raise ValueError("evaluation_semantics_unsupported")
        return value
    value = budgets.get("evaluation_semantics", EVALUATION_SEMANTICS_V2)
    if value not in {EVALUATION_SEMANTICS_V1, EVALUATION_SEMANTICS_V2}:
        raise ValueError("evaluation_semantics_unsupported")
    if optimizer_contract(row) == SPAN_GROUNDING_CONTRACT and value != EVALUATION_SEMANTICS_V2:
        raise ValueError("evaluation_semantics_unsupported")
    return value


def is_span_grounding(row) -> bool:
    return optimizer_contract(row) in {SPAN_GROUNDING_CONTRACT, CORRECTNESS_REPAIR_CONTRACT}


def selection_contract(row) -> str | None:
    """Frozen report-selection contract; ``None`` keeps the recorded legacy rules."""
    value = (row.get("budgets") or {}).get("selection_contract")
    if value is not None and value != SELECTION_CONTRACT:
        raise ValueError("selection_contract_unsupported")
    return value


def constraint_bounds(row) -> str | None:
    """Frozen constraint-acceptance contract; ``None`` keeps point-estimate rules."""
    value = (row.get("budgets") or {}).get("constraint_bounds")
    if value is not None and value != CONSTRAINT_BOUNDS_CONTRACT:
        raise ValueError("constraint_bounds_unsupported")
    return value


def selection_uncertainty(row) -> str | None:
    value = (row.get("budgets") or {}).get("selection_uncertainty")
    if value is not None and value != SELECTION_UNCERTAINTY_CONTRACT:
        raise ValueError("selection_uncertainty_unsupported")
    return value


def constraint_guided_feedback(row) -> str | None:
    value = (row.get("budgets") or {}).get("constraint_guided_feedback")
    if value is not None and value not in {
        CONSTRAINT_GUIDED_FEEDBACK_CONTRACT,
        CONSTRAINT_GUIDED_FEEDBACK_V2,
    }:
        raise ValueError("constraint_guided_feedback_unsupported")
    return value


def guided_feedback_active(row, spec, policy) -> bool:
    """D-7: all other families retain their frozen payload and training screen."""
    guided = constraint_guided_feedback(row)
    return bool(
        guided
        and selection_uncertainty(row)
        and policy.metric_constraints
        and spec.evaluation
        and spec.evaluation.metric in {"binary_f1", "value_weighted_recall"}
    )


def feedback_proposal(row) -> str | None:
    """Frozen feedback-envelope contract; ``None`` keeps the recorded envelope."""
    value = (row.get("budgets") or {}).get("feedback_proposal")
    if value is not None and value not in {FEEDBACK_PROPOSAL_V2, FEEDBACK_PROPOSAL_CONTRACT}:
        raise ValueError("feedback_proposal_unsupported")
    return value


def structural_proposal(row) -> str | None:
    """Frozen structural-proposer contract; ``None`` keeps the recorded envelope."""
    value = (row.get("budgets") or {}).get("structural_proposal")
    if value is not None and value not in {
        STRUCTURAL_PROPOSAL_V2,
        STRUCTURAL_PROPOSAL_V3,
        STRUCTURAL_PROPOSAL_V4,
    }:
        raise ValueError("structural_proposal_unsupported")
    return value


def strict_stage_schemas(row) -> bool:
    """Whether proposed llm stage schemas must be strict-compatible (v3)."""
    return structural_proposal(row) in {STRUCTURAL_PROPOSAL_V3, STRUCTURAL_PROPOSAL_V4}


def span_recipes(row) -> str | None:
    """Frozen span-recipe contract; ``None`` keeps the recorded candidate list."""
    value = (row.get("budgets") or {}).get("span_recipes")
    if value is not None and value not in {SPAN_RECIPES_CONTRACT, SPAN_HINT_RECIPES_CONTRACT}:
        raise ValueError("span_recipes_unsupported")
    return value


def instruction_envelope(row) -> str | None:
    """Frozen learned-step rendering; ``None`` keeps the legacy request bytes.

    ``row`` is a run row (``budgets``) or a revision's ``metrics`` wrapped as
    ``{"budgets": metrics}``; see :func:`revision_instruction_envelope`.
    """
    value = ((row or {}).get("budgets") or {}).get("instruction_envelope")
    if value is not None and value != INSTRUCTION_ENVELOPE_CONTRACT:
        raise ValueError("instruction_envelope_unsupported")
    return value


def instruction_envelope_snapshot(row) -> dict:
    """Revision ``metrics`` entry for the run's rendering; ``{}`` keeps legacy bytes."""
    value = instruction_envelope(row)
    return {"instruction_envelope": value} if value else {}


def revision_instruction_envelope(metrics) -> str | None:
    """The rendering an immutable revision snapshot was measured and is served with."""
    return instruction_envelope({"budgets": metrics or {}})


def is_selection_v2(row) -> bool:
    return selection_contract(row) == SELECTION_CONTRACT


def conditional_generation(row) -> str | None:
    value = (row.get("budgets") or {}).get("conditional_generation")
    if value is not None and value != CONDITIONAL_GENERATION_CONTRACT:
        raise ValueError("conditional_generation_unsupported")
    return value


def plan_version_contract(row) -> dict:
    """Arguments for ``executor.execute`` derived from a frozen run row."""
    return {
        "contract": optimizer_contract(row),
        "conditional": is_conditional_workflows(row),
    }


def uses_evaluation_v2_fields(spec, policy) -> bool:
    """Whether a request carries fields only evaluation-semantics-v2 understands."""
    evaluation = spec.evaluation
    if evaluation is not None:
        if evaluation.metric in EVALUATION_V2_METRICS:
            return True
        if any(key in evaluation.model_fields_set for key in evaluation.V2_FIELDS):
            return True
        for check in evaluation.checks:
            if any(key in check.model_fields_set for key in check.V2_FIELDS):
                return True
    for constraint in getattr(policy, "metric_constraints", []):
        if constraint.metric in EVALUATION_V2_METRICS:
            return True
    return False


def dataset_layout(contract, *, report, fixture, evaluation, proof_rows=None):
    """Protocol counts ``(train+dev, selection, calibration, final)`` and split sizes.

    Report runs under the correctness contract generate only what they consume:
    training, development and final rows. Legacy layouts are unchanged. Labeled
    report-selection-v2 runs (``proof_rows``) generate no training/development
    rows, which labeled examples replace, and size final rows for their purpose.
    """
    counts = ((22, 4, 2, 4) if evaluation else (8, 4, 2, 4)) if fixture else (200, 80, 40, 80)
    if contract and report:
        counts = (counts[0], 0, 0, counts[3])
    train, development = ((20, 2) if evaluation else (6, 2)) if fixture else (160, 40)
    if contract and report and proof_rows is not None:
        counts, train, development = (0, 0, 0, proof_rows), 0, 0
    return {
        "layout": REPORT_DATASET_LAYOUT if contract and report else LEGACY_DATASET_LAYOUT,
        "counts": counts,
        "phases": {
            "train": train,
            "development": development,
            "selection": counts[1],
            "calibration": counts[2],
            "final": counts[3],
        },
    }


def reuse_layout(row) -> str | None:
    """Dataset layout bound into reuse compatibility; ``None`` keeps legacy digests."""
    report = (row.get("budgets") or {}).get("execution_policy") == "comparison-report-v1"
    if is_task_metrics(row):
        return "task-dataset-v1"
    return REPORT_DATASET_LAYOUT if optimizer_contract(row) and report else None


def feedback_admission_value(value) -> dict | None:
    """Validate an exact production snapshot without interpreting research markers."""
    if value is None:
        return None
    if value not in (FEEDBACK_ADMISSION, SPECIALIST_FEEDBACK_ADMISSION):
        raise ValueError("feedback_admission_unsupported")
    return dict(value)


def reference_program_registry(row) -> str | None:
    """Read the optional source-workflow registry without changing older snapshots."""
    value = (row.get("budgets") or {}).get("reference_program_registry")
    if value is not None and value != "semantic-components-v7":
        raise ValueError("reference_program_registry_unsupported")
    return value
