"""Versioned standalone inputs, independent of hosted rows and deployment settings."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    model_serializer,
    model_validator,
)

from .contracts import FunctionSpec, Plan, SearchPreferences
from .frozen_options import SPECIALIST_FEEDBACK_ADMISSION
from .local_models import LocalModel, NetworkPolicy
from .local_state import RunLimits


class _Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, hide_input_in_errors=True, allow_inf_nan=False
    )


class ModelRoles(_Contract):
    candidates: tuple[str, ...] = Field(min_length=1, max_length=128)
    generation: str | None = None
    construction: str | None = None
    reflection: str | None = None
    judge: str | None = None
    evaluator: str | None = None

    @model_validator(mode="after")
    def valid_names(self):
        names = [
            *self.candidates,
            self.generation,
            self.construction,
            self.reflection,
            self.judge,
            self.evaluator,
        ]
        if any(v is not None and (not v or len(v) > 256) for v in names):
            raise ValueError("model_role_invalid")
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError("duplicate_candidate_model")
        return self


class DatasetOptions(_Contract):
    # These are training sizes. Development and confirmation retain their own frozen layout.
    training_target: StrictInt = Field(default=160, ge=32, le=640)
    training_minimum: StrictInt = Field(default=32, ge=32, le=640)
    inputs: tuple[dict[str, Any], ...] | None = Field(default=None, min_length=1, max_length=10000)

    @model_validator(mode="after")
    def bounded_minimum(self):
        if self.training_minimum > self.training_target:
            raise ValueError("dataset_policy_invalid")
        return self


class FrozenSemantics(_Contract):
    # New local producers freeze one reviewed contract. Hosted adapters retain older readers.
    optimizer_contract_version: Literal["optimizer-correctness-v8"] = "optimizer-correctness-v8"
    evaluation_semantics: Literal["evaluation-semantics-v3"] = "evaluation-semantics-v3"
    selection_contract: Literal["report-selection-v2"] = "report-selection-v2"
    instruction_envelope: Literal["instruction-envelope-v1"] = "instruction-envelope-v1"
    structural_proposal: Literal["structural-proposal-v4"] = "structural-proposal-v4"
    feedback_proposal: Literal["feedback-proposal-v3"] = "feedback-proposal-v3"
    span_recipes: Literal["span-recipes-v3"] = "span-recipes-v3"
    conditional_generation: Literal["conditional-generation-v2"] = "conditional-generation-v2"
    constraint_bounds: Literal["constraint-bounds-v1"] = "constraint-bounds-v1"
    selection_uncertainty: Literal["selection-uncertainty-v1"] = "selection-uncertainty-v1"
    constraint_guided_feedback: Literal["constraint-guided-feedback-v1"] = (
        "constraint-guided-feedback-v1"
    )
    feedback_admission: dict[str, Any] = Field(
        default_factory=lambda: dict(SPECIALIST_FEEDBACK_ADMISSION)
    )
    task_metrics_enabled: Literal[True] = True
    conditional_workflows_enabled: Literal[True] = True
    generation_version: Literal[
        "dataset-v3", "dataset-v4", "dataset-v5", "dataset-v6", "dataset-v7"
    ] = (
        "dataset-v6"
    )
    # Absent on historical serialized requests: preserve their digest and v1 replay.
    generation_plan_version: (
        Literal[
            "generation-plan-v1", "generation-plan-v2", "generation-plan-v3", "generation-plan-v4"
        ]
        | None
    ) = None
    task_proof_policy: Literal["best-effort-v1"] | None = None
    input_admission_policy: Literal["input-admission-v1"] | None = None
    construction_version: Literal["candidate-construction-v2"] = "candidate-construction-v2"
    # Absent unless set: propagation twins and described native choices (runtime dev6).
    native_kernels: Literal["native-kernels-v1"] | None = None

    @model_serializer(mode="wrap")
    def preserve_legacy_identity(self, handler):
        value = handler(self)
        if self.generation_plan_version is None:
            value.pop("generation_plan_version", None)
        if self.task_proof_policy is None:
            value.pop("task_proof_policy", None)
        if self.input_admission_policy is None:
            value.pop("input_admission_policy", None)
        if self.native_kernels is None:
            value.pop("native_kernels", None)
        return value

    @model_validator(mode="after")
    def reviewed_feedback(self):
        if self.feedback_admission != SPECIALIST_FEEDBACK_ADMISSION:
            raise ValueError("feedback_admission_unsupported")
        # dataset-v7 writes one scenario line per row; only plan v4 carries it.
        if (self.generation_version == "dataset-v7") != (
            self.generation_plan_version == "generation-plan-v4"
        ):
            raise ValueError("generation_plan_invalid")
        return self


class CompileRequest(_Contract):
    version: Literal["compiler-request-v1"] = "compiler-request-v1"
    spec: FunctionSpec
    preferences: SearchPreferences = Field(default_factory=SearchPreferences)
    limits: RunLimits
    seed: StrictInt = Field(default=7, ge=0, le=2**31 - 1)
    roles: ModelRoles
    dataset: DatasetOptions = Field(default_factory=DatasetOptions)
    semantics: FrozenSemantics = Field(
        default_factory=lambda: FrozenSemantics(
            generation_plan_version="generation-plan-v3",
            task_proof_policy="best-effort-v1",
            input_admission_policy="input-admission-v1",
        )
    )

    @model_validator(mode="after")
    def user_owned_reference(self):
        if self.spec.reference_binding is not None:
            raise ValueError("hosted_reference_unsupported")
        return self


class LocalConfiguration(_Contract):
    version: Literal["compiler-models-v1"] = "compiler-models-v1"
    models: tuple[LocalModel, ...] = Field(min_length=1, max_length=256)
    network: NetworkPolicy

    @model_validator(mode="after")
    def unique_models(self):
        if len({m.id for m in self.models}) != len(self.models):
            raise ValueError("duplicate_model_id")
        return self


def validate_judge(spec, roles):
    if (
        spec.evaluator == "rubric" or (spec.evaluation and spec.evaluation.criteria)
    ) and roles.judge is None:
        raise ValueError("judge_model_required")


def validate_configuration(
    request: CompileRequest, config: LocalConfiguration
) -> dict[str, LocalModel]:
    """Reject missing model identities and unpriced cost policy before provider I/O."""
    models = {m.id: m for m in config.models}
    validate_judge(request.spec, request.roles)
    if request.dataset.inputs is None and request.roles.generation is None:
        raise ValueError("generation_model_required")
    if (
        request.spec.evaluation_pending
        or (request.spec.evaluator == "rubric" and not request.spec.rubric)
    ) and request.roles.evaluator is None:
        raise ValueError("evaluation_model_required")
    if request.spec.output_token_policy == "request" and any(
        call.max_tokens is None for call in request.spec.calls
    ):
        raise ValueError("request_output_limit_required")
    required = {call.model for call in request.spec.calls} | set(request.roles.candidates)
    required.update(
        v for k, v in request.roles.model_dump().items() if k != "candidates" and v is not None
    )
    if not required <= models.keys():
        raise ValueError("model_not_configured")
    chat_roles = {call.model for call in request.spec.calls}
    chat_roles.update(
        v for k, v in request.roles.model_dump().items() if k != "candidates" and v is not None
    )
    if any("chat" not in models[name].capabilities for name in chat_roles):
        raise ValueError("role_requires_chat_model")
    policy = request.preferences
    if (
        policy.objective == "cost"
        or policy.max_cost_per_1000 is not None
        or policy.max_cost_ratio is not None
        or request.limits.max_cost_usd is not None
    ) and any(models[name].prices is None for name in required):
        raise ValueError("price_required")
    return models


class CompiledAlternative(_Contract):
    candidate_id: str
    plan: Plan
    eligible: bool
    evidence: dict[str, Any]


class CompileResult(_Contract):
    version: Literal["compiler-result-v1"] = "compiler-result-v1"
    request_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal["completed", "no_alternative", "partial", "cancelled"]
    spec: FunctionSpec | None = None
    alternatives: tuple[CompiledAlternative, ...] = ()
    report: dict[str, Any] = Field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    stop_reason: str | None = None
