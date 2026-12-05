"""Bounded training-feedback proposals; durable transport owns dispatch identity."""

import json
import re
from collections.abc import Awaitable, Callable

from .components import registry
from .contracts import Plan, canonical, digest
from .proposals import NATIVE_EDIT_GUIDANCE, ProposalTransport, plan_schema
from .recipes import validate_proposal
from .strict_schema import fix_stage_schemas

# Frozen by feedback-admission-v1 (``budgets.feedback_admission.feedback_scope``).
PRIMITIVE_SCOPE = "instructions-or-primitive-v1"

# feedback-proposal-v2: the same reference rule the structural proposer states.
# It describes syntax only; adding steps stays allowed.
REFERENCE_SYNTAX = (
    "Step inputs are references: input# (optionally with a JSON pointer, such as "
    "input#/text) for the function input, or a prior step ID followed by #, such as "
    "draft# or draft#/answer. A bare step ID is invalid."
)


async def propose_feedback(
    spec,
    parent,
    rows,
    observations,
    transport: ProposalTransport,
    models,
    primitives,
    *,
    round_index,
    parent_index,
    objective,
    conditional=False,
    reference_syntax=False,
    on_invalid: Callable[[str, str], Awaitable[None]] | None = None,
    strict_schemas=False,
    constraint_guided=None,
    include_registry=False,
    capability_check=None,
    registry_version=None,
    registry_prices=None,
    feedback_scope=None,
    effective_native_edits=False,
    component_registry_version=None,
    component_targets=(),
    checkpoint: Callable[..., Awaitable[dict | None]] | None = None,
    semantics=None,
    model: str,
    payload: dict | None = None,
    operation_suffix: str = "",
    validate_extra: Callable[[Plan, list[Plan]], None] | None = None,
    validator: Callable[..., Plan] | None = None,
) -> list[Plan]:
    """``on_invalid(candidate_digest, reason)`` reports each dropped proposal.

    ``strict_schemas`` (structural-proposal-v3) adds a missing object ``type`` to llm
    stage schemas and rejects other strict-mode violations
    (``invalid_feedback_proposal:strict_schema_incompatible``). The payload is unchanged.

    ``feedback_scope="instructions-or-primitive-v1"`` (feedback-admission-v1) lets
    narrow constraint-guided feedback insert or substitute one primitive step;
    ``None`` keeps the instruction-only scope and its bytes.
    Optional async ``checkpoint(key, value=None)`` freezes each
    actual request before dispatch. Pending work then reuses identical bytes even
    when the pool or live resources change. Callers choose whether to checkpoint.

    ``model`` is an explicit role binding. ``payload`` permits frozen caller
    decorations; ``validate_extra`` adds synchronous eligibility checks.
    """
    if not 0 <= round_index < 2 or not 0 <= parent_index < 2:
        raise ValueError("feedback_round_limit")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("feedback_model_required")
    validate = validator or validate_proposal
    if payload is None:
        payload = feedback_payload(
            spec,
            parent,
            rows,
            observations,
            models,
            objective,
            conditional=conditional,
            reference_syntax=reference_syntax,
            constraint_guided=constraint_guided,
            primitives=primitives if include_registry else None,
            registry_version=registry_version,
            registry_prices=registry_prices,
            feedback_scope=feedback_scope,
            effective_native_edits=effective_native_edits,
            component_registry_version=component_registry_version,
            component_targets=component_targets,
            semantics=semantics,
        )
    operation = f"feedback:{round_index}:{parent_index}:{parent.digest}" + operation_suffix
    if checkpoint is not None:
        payload = (await checkpoint(operation + ":request", {"payload": payload}))["payload"]
    response = await transport.call(
        model,
        payload,
        operation=operation,
        protect_qualification=True,
    )
    result = {}
    duplicates = []

    async def accept(response, *, repair=False):
        candidates = response.get("plans", [])
        if not isinstance(candidates, list):
            return
        for raw in candidates[:2]:
            try:
                if strict_schemas:
                    raw = fix_stage_schemas(raw)
                narrow = constraint_guided is not None and constraint_guided.get(
                    "narrow_scope", True
                )
                if narrow and isinstance(raw, dict):
                    # The schema permits omission of plan-level defaults. Inherit
                    # them from the frozen parent rather than inventing a scope change.
                    raw = {
                        "version": parent.version,
                        "fallback": parent.fallback,
                        "max_items": parent.max_items,
                        **raw,
                    }
                if narrow and feedback_scope == PRIMITIVE_SCOPE:
                    from .feedback_guidance import primitive_scope_violation

                    reason = primitive_scope_violation(
                        parent, Plan.model_validate(raw), spec, primitives
                    )
                    if reason is not None:
                        if on_invalid is not None:
                            await on_invalid(_proposal_digest(raw), reason)
                        continue
                elif narrow:
                    from .feedback_guidance import (
                        explicit_scope_violation,
                        structure_preserving,
                    )

                    if explicit_scope_violation(parent, raw, spec):
                        if on_invalid is not None:
                            await on_invalid(_proposal_digest(raw), "feedback_scope_violation")
                        continue
                    candidate = Plan.model_validate(raw)
                    if not structure_preserving(parent, candidate, spec):
                        if on_invalid is not None:
                            await on_invalid(_proposal_digest(raw), "feedback_scope_violation")
                        continue
                plan = validate(
                    raw,
                    spec,
                    models,
                    primitives,
                    strict_schemas=strict_schemas,
                    effective_native_edits=effective_native_edits,
                )
                refused = capability_check(plan) if capability_check is not None else None
                if refused:
                    raise ValueError(refused)
                if plan.version == "function-plan-v5" and not conditional:
                    if on_invalid is not None:
                        await on_invalid(
                            _proposal_digest(raw), "invalid_feedback_proposal:v5_disabled"
                        )
                    continue
                if validate_extra is not None:
                    validate_extra(plan, list(result.values()))
            except (ValueError, KeyError, TypeError) as exc:
                duplicate = str(exc) == "execution_duplicate_candidate"
                if on_invalid is not None:
                    await on_invalid(
                        _proposal_digest(raw),
                        "execution_duplicate_candidate"
                        if duplicate
                        else "invalid_feedback_proposal:" + rejection_code(exc),
                    )
                if duplicate and not repair and len(canonical(raw).encode()) <= 16384:
                    duplicates.append(raw)
                continue
            if plan.digest != parent.digest:
                result[plan.digest] = plan

    await accept(response)
    if duplicates:
        from seldon_runtime.provider_error import ProviderError

        repair = {
            **payload,
            "messages": [
                *payload["messages"],
                {
                    "role": "user",
                    "content": canonical(
                        {
                            "instruction": "Repair these execution_duplicate_candidate "
                            "proposals once. Return at most two execution-distinct plans; "
                            "step renames do not create novelty.",
                            "rejected": duplicates,
                        }
                    ),
                },
            ],
        }
        if checkpoint is not None:
            repair = (await checkpoint(operation + ":novelty-repair:request", {"payload": repair}))[
                "payload"
            ]
        try:
            repaired = await transport.call(
                model,
                repair,
                operation=operation + ":novelty-repair",
                protect_qualification=True,
            )
            await accept(repaired, repair=True)
        except (ValueError, TimeoutError, ProviderError) as exc:
            import logging

            logging.getLogger(__name__).warning(
                "prompt_feedback_repair_failed",
                extra={
                    "operation": "prompt_feedback_repair_failed",
                    "entity_id": parent.digest,
                    "correlation_id": parent.digest,
                    "error_type": type(exc).__name__,
                },
                exc_info=True,
            )
            if on_invalid is not None:
                await on_invalid(parent.digest, "feedback_novelty_repair_failed")
    return list(result.values())


_CODE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b")


def rejection_code(exc):
    """Stable snake_case reason from a validation error; never proposal text."""
    messages = []
    errors = getattr(exc, "errors", None)
    if callable(errors):
        try:
            messages = [str(e.get("msg", "")) for e in errors()]
        except Exception:  # noqa: BLE001 - fall back to the generic code
            messages = []
    elif isinstance(exc, ValueError) and exc.args and isinstance(exc.args[0], str):
        messages = [exc.args[0]]
    for message in messages:
        found = _CODE.search(message)
        if found:
            return found.group(1)
    return "invalid_proposal"


def _proposal_digest(raw):
    try:
        return digest(raw)
    except (TypeError, ValueError):
        return digest(repr(raw))


def _absolute_error(spec, outcome, row):
    """AC-N07: weighted absolute error of a numeric prediction, else ``None``."""
    from .task_metrics import _is_number, pointer_value

    evaluation = spec.evaluation
    if evaluation is None or evaluation.metric not in {"within_tolerance", "mean_absolute_error"}:
        return None
    try:
        prediction = outcome.get("prediction")
        if evaluation.prediction_path:
            prediction = pointer_value(prediction, evaluation.prediction_path)
    except ValueError:
        return None
    label = row.get("expected")
    if not _is_number(prediction) or not _is_number(label):
        return None
    return abs(float(prediction) - float(label))


def feedback_payload(
    spec,
    parent,
    rows,
    observations,
    models,
    objective,
    *,
    conditional=False,
    reference_syntax=False,
    constraint_guided=None,
    primitives=None,
    registry_version=None,
    registry_prices=None,
    feedback_scope=None,
    effective_native_edits=False,
    component_registry_version=None,
    component_targets=(),
    semantics=None,
):
    by_input = {o["input"]: o for o in observations}
    examples, used = [], 0
    numeric = spec.evaluation is not None and spec.evaluation.metric in {
        "within_tolerance",
        "mean_absolute_error",
    }
    if numeric:
        # Largest weighted errors first, so the bounded payload shows the worst rows.
        rows = sorted(
            rows,
            key=lambda row: (
                -(
                    (_absolute_error(spec, by_input.get(digest(row["input"]), {}), row) or 0)
                    * float(row.get("weight", 1))
                )
            ),
        )
    # Only training may be reflected. Development is ranking evidence, not prompt input.
    for row in rows:
        if row.get("role", "training") != "training":
            continue
        outcome = by_input.get(digest(row["input"]), {})
        if outcome.get("passed") is True:
            continue
        example = {
            "input": row["input"],
            "actual": outcome.get("prediction", outcome.get("actual")),
            "error": outcome.get("status", outcome.get("error")),
            "feedback": outcome.get("feedback"),
        }
        if "expected" in row:
            example["expected"] = row["expected"]
        if numeric and (error := _absolute_error(spec, outcome, row)) is not None:
            example["absolute_error"] = error
        size = len(canonical(example).encode())
        if used + size > 32768:
            continue
        examples.append(example)
        used += size
        if len(examples) == 8:
            break
    task = spec.model_dump(include={"calls", "bindings", "input_schema", "output_schema"})
    if spec.reference_program is not None:
        task["reference_program"] = spec.reference_program.model_dump(mode="json")
        component_registry_version = component_registry_version or "semantic-components-v7"
    if effective_native_edits and spec.evaluation is None:
        task.update(spec.model_dump(include={"evaluator", "rubric"}))
    payload = {
        "messages": [
            {
                "role": "system",
                "content": (
                    "Improve the complete function using measured training failures. "
                    "Return {plans:[...]} with at most two plans. Preserve original "
                    "instructions, bindings and output schema. Use only listed models "
                    "and typed operations. Never invent labels or executable code. "
                    "Routing scores are not calibrated probabilities."
                    + (" " + REFERENCE_SYNTAX if reference_syntax else "")
                ),
            },
            {
                "role": "user",
                "content": canonical(
                    {
                        "task": task,
                        "parent": parent.model_dump(),
                        "objective": objective,
                        "metric": spec.evaluation.model_dump(exclude={"examples"})
                        if spec.evaluation
                        else None,
                        "training_feedback": examples,
                        "plan_schema": plan_schema(
                            conditional=conditional,
                            reference_program=component_registry_version
                            == "semantic-components-v7",
                        ),
                        "models": models,
                    }
                ),
            },
        ],
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
    }
    if effective_native_edits:
        payload["messages"][0]["content"] += " " + NATIVE_EDIT_GUIDANCE
    primitive_scope = feedback_scope == PRIMITIVE_SCOPE
    if constraint_guided is not None:
        from .feedback_guidance import (
            BALANCED_NOTE,
            SCOPE_NOTE,
            SCOPE_NOTE_PRIMITIVE_V1,
            TARGET_NOTE,
            balanced_evidence,
        )

        if spec.evaluation is None or spec.evaluation.metric not in {
            "binary_f1",
            "value_weighted_recall",
        }:
            raise ValueError("constraint_guided_feedback_requires_binary")
        target = constraint_guided["target"]
        examples, summary = balanced_evidence(
            spec.evaluation,
            rows,
            observations,
            target,
            round_index=constraint_guided.get("round_index", 0),
            parent_index=constraint_guided.get("parent_index", 0),
            parent_key=parent.digest,
            semantics=semantics,
        )
        body = json.loads(payload["messages"][1]["content"])
        body.update(
            target=target,
            training_feedback=examples,
            evidence_summary=summary,
            models=(
                sorted({step.model for step in parent.steps if step.model})
                if constraint_guided.get("narrow_scope", True)
                else models
            ),
        )
        payload["messages"][1]["content"] = canonical(body)
        note = SCOPE_NOTE_PRIMITIVE_V1 if primitive_scope else SCOPE_NOTE
        if effective_native_edits:
            note = note.replace(
                "change each step's appended instruction",
                "change each step's effective full-context appended instruction",
            ).replace(
                "Change only each step's appended instruction",
                "Change only each step's effective full-context appended instruction",
            )
        payload["messages"][0]["content"] += (
            (note if constraint_guided.get("narrow_scope", True) else "")
            + TARGET_NOTE
            + BALANCED_NOTE
        )
    # None preserves frozen pre-v3 envelopes; an empty list still advertises kernels.
    if primitives is not None:
        body = json.loads(payload["messages"][1]["content"])
        narrow = constraint_guided is not None and constraint_guided.get("narrow_scope", True)
        if (
            narrow
            and not primitive_scope
            and component_registry_version != "semantic-components-v4"
        ):
            # Legacy narrow scope: only primitives the parent already uses.
            primitives = [p for p in primitives if p["model"] in body["models"]]
        llm_models = [m for m in body["models"] if m not in {p["model"] for p in primitives}]
        body["component_registry"] = (
            registry(llm_models, primitives, version=registry_version, prices=registry_prices)
            if registry_version and component_registry_version is None
            else registry(
                body["models"],
                primitives,
                version=component_registry_version,
                prices=registry_prices
                if component_registry_version == "semantic-components-v7"
                else None,
                targets=component_targets,
            )
        )
        payload["messages"][1]["content"] = canonical(body)
    return payload
