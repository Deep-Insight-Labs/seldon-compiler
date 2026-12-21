"""Bounded structural proposal and repair; durable transport owns paid-attempt identity."""

import re
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from pydantic import ValidationError
from seldon_runtime.provider_error import ProviderError
from seldon_runtime.semantic import (
    CHUNK_OPERATORS,
    NEW_OPERATORS,
    SPAN_REVIEW_OPERATORS,
)

from .components import registry
from .contracts import FunctionSpec, Plan, canonical, digest
from .events import SearchEvent
from .recipes import validate_proposal

CONSTRUCTION_VERSION = "candidate-construction-v2"
# structural-proposal-v2: the plan contract the validator enforces, stated up front.
STRUCTURAL_GUIDANCE = (
    "Contract rules: every llm, choice or extract step needs both model and call (an "
    "original call ID). A plan that uses align_spans, project_records, any other typed "
    "operator from the registry, or output_binding=stage must declare version "
    "function-plan-v3. Kernel config keys are exactly those in the component registry; "
    "object takes fields, a list of output property names."
)
REPAIR_GUIDANCE = (
    " Keep each program's typed operators and kernel steps and fix only the reported "
    "errors; do not replace a multi-step program with a single model call."
)
# structural-proposal-v3: llm stage schemas are sent in strict structured-output mode.
STRICT_GUIDANCE = (
    "Each llm output_schema is used in strict structured-output mode: the root and "
    'every object node need "type": "object", "additionalProperties": false and every '
    "property listed in required; do not use allOf, not, if/then/else or dependent "
    "keywords."
)

NATIVE_EDIT_GUIDANCE = (
    "Native steps with view=bindings ignore appended instructions: omit prompt and "
    "do not propose instruction edits on those steps. Full-context instructions remain "
    "editable; native configuration edits follow the mode contract."
)


def _guidance(contract):
    """System-prompt suffix for a frozen contract (``True`` means v2, for callers
    that predate v3)."""
    if not contract:
        return ""
    text = " " + STRUCTURAL_GUIDANCE
    if contract in {"structural-proposal-v3", "structural-proposal-v4"}:
        text += " " + STRICT_GUIDANCE
    if contract == "structural-proposal-v4":
        text += " " + NATIVE_EDIT_GUIDANCE
    return text


_V3_OPERATORS = NEW_OPERATORS | SPAN_REVIEW_OPERATORS | {
    "normalize_text", "chunk_text", "retrieve_candidates", "exact_links", "resolve_links",
    "assemble_records",
}  # fmt: skip
_V4_OPERATORS = CHUNK_OPERATORS
_ORDER = ("function-plan-v1", "function-plan-v2", "function-plan-v3", "function-plan-v4")


def normalize_proposal(raw, spec, models, *, strict=False):
    """Deterministic contract fixes for a model-written plan (structural-proposal-v2).

    Raises the version to the minimum its operators and bindings need (never
    lowers it and never enables v5 control flow), and fills a missing ``call`` or
    ``model`` only when exactly one value is permitted. Everything else is left for
    validation to accept or reject. ``strict`` (v3) also adds ``type: "object"`` to
    llm stage-schema nodes that declare ``properties`` without a type.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("steps"), list):
        return raw
    if strict:
        from .strict_schema import fix_stage_schemas

        raw = fix_stage_schemas(raw)
    steps = []
    needed = 0
    for step in raw["steps"]:
        if not isinstance(step, dict):
            return raw
        step = dict(step)
        op = step.get("op")
        if op in {"llm", "choice", "extract"}:
            if not step.get("call") and len(spec.calls) == 1:
                step["call"] = spec.calls[0].id
            if op == "llm" and not step.get("model") and len(models) == 1:
                step["model"] = models[0]
        config = step.get("config") if isinstance(step.get("config"), dict) else {}
        if op in _V4_OPERATORS or step.get("over") or step.get("max_chunks") is not None:
            needed = max(needed, 3)
        elif (
            op in _V3_OPERATORS
            or step.get("output_binding") == "stage"
            or config.get("view") == "bindings"
            or config.get("mode") in {"pairs", "spans", "records"}
        ):
            needed = max(needed, 2)
        steps.append(step)
    version = raw.get("version") or "function-plan-v1"
    if version in _ORDER and _ORDER.index(version) < needed:
        version = _ORDER[needed]
    return {**raw, "version": version, "steps": steps}


def plan_schema(*, extended=True, conditional=False, reference_program=False):
    schema = Plan.model_json_schema()
    from seldon_runtime.semantic import NATIVE_KERNEL_OPERATORS

    operations = schema["$defs"]["Step"]["properties"]["op"]
    operations["enum"] = [op for op in operations["enum"] if op not in NATIVE_KERNEL_OPERATORS]
    if not reference_program:
        operations = schema["$defs"]["Step"]["properties"]["op"]
        operations["enum"] = [op for op in operations["enum"] if op not in SPAN_REVIEW_OPERATORS]
    from seldon_runtime.research_kernels import active

    runtime = active()
    if runtime is None or not runtime.synthesis_enabled:
        ops = schema["$defs"]["Step"]["properties"]["op"]["enum"]
        schema["$defs"]["Step"]["properties"]["op"]["enum"] = [
            op for op in ops if op != "generated_kernel"
        ]
    if not conditional:
        step = schema["$defs"]["Step"]["properties"]
        step["op"]["enum"] = [
            v for v in step["op"]["enum"] if v not in {"branch", "merge", "return"}
        ]
        for name in ("next", "predicate", "true_next", "false_next", "incoming", "bind_call"):
            step.pop(name, None)
        schema["$defs"].pop("Predicate", None)
        schema["properties"]["version"]["enum"] = [
            v for v in schema["properties"]["version"]["enum"] if v != "function-plan-v5"
        ]
    if not extended:
        step = schema["$defs"]["Step"]["properties"]
        hidden = NEW_OPERATORS | CHUNK_OPERATORS
        step["op"]["enum"] = [v for v in step["op"]["enum"] if v not in hidden]
        for name in ("over", "max_chunks"):
            step.pop(name, None)
        versions = schema["properties"]["version"]["enum"]
        schema["properties"]["version"]["enum"] = [v for v in versions if v != "function-plan-v4"]
    return schema


def proposal_payload(
    spec,
    models,
    primitives,
    *,
    guidance=None,
    registry_version=None,
    registry_prices=None,
    component_registry_version=None,
    component_targets=(),
):
    """``guidance`` is the frozen structural contract (``True`` is treated as v2).

    The private platform decorates this base payload for historical research runs.
    """
    task = spec.model_dump(include={"calls", "bindings", "inputs", "input_schema", "output_schema"})
    if spec.reference_program is not None:
        task["reference_program"] = spec.reference_program.model_dump(mode="json")
        component_registry_version = component_registry_version or "semantic-components-v7"
    if guidance == "structural-proposal-v4":
        task["evaluation"] = (
            spec.evaluation.model_dump(exclude={"examples"}) if spec.evaluation else None
        )
        if spec.evaluation is None:
            task.update(spec.model_dump(include={"evaluator", "rubric"}))
    payload = {
        "messages": [
            {
                "role": "system",
                "content": "Propose up to two COMPLETE linear pipelines for the original task. "
                "Return {plans:[...]}. Use only the provided plan schema, model IDs, call IDs and "
                "component registry. Inputs are JSON pointers to input# or prior step IDs. "
                "No executable code, tools, side effects or invented answers. Original "
                "instructions "
                "remain present. Intermediate stages must set output_binding=stage and declare "
                "their output_schema. Their instructions specify partial responsibilities; final "
                "assembly must preserve every required field and the complete original task. "
                "Consider typed extraction, exact source alignment, decision fields and remaining "
                "LLM transformations. Unsupported compositions should be omitted."
                + _guidance(guidance),
            },
            {
                "role": "user",
                "content": canonical(
                    {
                        "spec": task,
                        "plan_schema": plan_schema(
                            reference_program=component_registry_version
                            == "semantic-components-v7",
                            conditional=spec.reference_program is not None
                            and spec.reference_program.version == "function-plan-v5",
                        ),
                        "models": models,
                        "component_registry": registry(
                            models,
                            primitives,
                            version=component_registry_version or registry_version,
                            prices=registry_prices,
                            targets=component_targets,
                        ),
                    }
                ),
            },
        ],
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
    }
    if spec.reference_program is not None:
        payload["messages"][0]["content"] = payload["messages"][0]["content"].replace(
            "COMPLETE linear pipelines", "COMPLETE bounded pipelines"
        )
    return payload


def validation_errors(exc):
    if isinstance(exc, ValidationError):
        # Never persist provider content, exception input/context or internal paths as errors.
        return [
            {"code": e["type"], "path": list(e["loc"])}
            for e in exc.errors(include_input=False, include_url=False)[:8]
        ]
    code = str(exc)
    # v3 strict rejections carry their violation, which repair needs to fix it.
    strict, _, detail = code.partition(":")
    if strict == "strict_schema_incompatible" and re.fullmatch(r"[a-zA-Z_:]{1,60}", detail):
        return [{"code": code}]
    return [
        {"code": code if code.replace("_", "").isalnum() and len(code) < 80 else "invalid_program"}
    ]


class ProposalTransport(Protocol):
    """Async model dispatch; caller transport owns admission, receipts and timeouts."""

    async def call(
        self, model: str, payload: dict, *, operation: str, protect_qualification: bool
    ) -> Any: ...


async def propose_programs(
    spec: FunctionSpec,
    models: list[str],
    primitives: list[dict],
    transport: ProposalTransport,
    emit: Callable[[SearchEvent], Awaitable[None]],
    allow_repair: Callable[[], Awaitable[bool]],
    *,
    model: str,
    contract: str | bool | None = None,
    payload: dict | None = None,
    operation_suffix: str = "",
    validate_extra: Callable[[Plan, list[Plan]], None] | None = None,
    normalizer: Callable[..., Any] | None = None,
    validator: Callable[..., Plan] | None = None,
) -> list[Plan]:
    """Await real structural generation and at most one budget-authorized repair.

    ``model`` is the explicit construction-role binding. ``payload`` can carry
    frozen caller decorations; validation and bounded repair remain shared.
    ``validate_extra`` is a synchronous extra eligibility check; the platform uses
    it for historical experimental execution-duplicate rules.
    """
    v2 = contract is not None
    strict = contract in {"structural-proposal-v3", "structural-proposal-v4"}
    if not isinstance(model, str) or not model.strip():
        raise ValueError("proposal_model_required")
    if payload is None:
        payload = proposal_payload(spec, models, primitives, guidance=contract)
    suffix = operation_suffix
    normalize = normalizer or normalize_proposal
    validate = validator or validate_proposal
    try:
        result = await transport.call(
            model,
            payload,
            operation="propose:structures:v2" + suffix,
            protect_qualification=True,
        )
    except (ValueError, TimeoutError, ProviderError):
        await emit(
            SearchEvent(
                kind="unavailable",
                candidate=digest("structural_proposal"),
                phase="construction",
                reason="structural_proposal_unavailable",
            )
        )
        return []
    valid, rejected, errors = [], [], []

    async def accept(response, method, limit):
        items = response.get("plans", []) if isinstance(response, dict) else []
        if not isinstance(items, list):
            items = []
        for item in items[:limit]:
            if v2:
                item = normalize(item, spec, models, strict=strict)
            try:
                plan = validate(
                    item,
                    spec,
                    models,
                    primitives,
                    strict_schemas=strict,
                    effective_native_edits=contract == "structural-proposal-v4",
                )
                if plan.version == "function-plan-v5" and (
                    spec.reference_program is None
                    or spec.reference_program.version != "function-plan-v5"
                ):
                    raise ValueError("conditional_workflows_disabled_for_legacy_proposal")
                if validate_extra is not None:
                    validate_extra(plan, valid)
            except (ValueError, KeyError, TypeError) as exc:
                await emit(
                    SearchEvent(
                        kind="rejected",
                        candidate=digest(item),
                        phase="construction",
                        reason="execution_duplicate_candidate"
                        if str(exc) == "execution_duplicate_candidate"
                        else "ignored_native_prompt"
                        if str(exc) == "ignored_native_prompt"
                        else "invalid_structural_proposal",
                        creation_method=method,
                    )
                )
                if method == "model_proposal" and len(canonical(item).encode()) <= 16384:
                    rejected.append(item)
                    errors.append(validation_errors(exc))
                continue
            valid.append(plan)
            await emit(
                SearchEvent(
                    kind="candidate",
                    candidate=plan.digest,
                    phase="construction",
                    reason="valid_structural_proposal",
                    program=plan.model_dump(),
                    creation_method=method,
                )
            )

    await accept(result, "model_proposal", 2)
    if rejected and await allow_repair():
        repair = {
            **payload,
            "messages": [
                *payload["messages"],
                {
                    "role": "user",
                    "content": canonical(
                        {
                            "instruction": "Repair rejected programs with the same contract and "
                            "components. Return {plans:[...]}; at most one repair "
                            "per program." + (REPAIR_GUIDANCE if v2 else ""),
                            "rejected": rejected,
                            "errors": errors,
                        }
                    ),
                },
            ],
        }
        try:
            repaired = await transport.call(
                model,
                repair,
                operation="propose:repair:v2" + suffix,
                protect_qualification=True,
            )
            await accept(repaired, "model_repair", len(rejected))
        except (ValueError, TimeoutError, ProviderError):
            await emit(
                SearchEvent(
                    kind="unavailable",
                    candidate=digest(rejected),
                    phase="construction",
                    reason="structural_repair_unavailable",
                    creation_method="model_repair",
                )
            )
    return list({p.digest: p for p in valid}.values())
