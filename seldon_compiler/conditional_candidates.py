"""Bounded generic control-flow templates informed only by training observations.

These are search candidates, never assumptions of quality. Models retain the
original contract; measured development performance selects their routing rules.
"""

from __future__ import annotations

import math
from collections import Counter

from seldon_runtime.conditional import LEARNED_OPS, canonical_graph

from .contracts import Plan, Step, canonical, digest
from .recipes import validate_program


def _training(rows):
    return [row for row in rows if row.get("role", "training") == "training"]


def _scalars(value, path="", depth=0):
    if depth > 2:
        return []
    if isinstance(value, dict):
        return [
            item
            for key in sorted(value)[:16]
            for item in _scalars(
                value[key], path + "/" + key.replace("~", "~0").replace("/", "~1"), depth + 1
            )
        ]
    if type(value) in {str, bool} or type(value) in {int, float} and math.isfinite(value):
        return [(path, value)]
    return []


def _gates(rows, *, output=False):
    """Observed scalars, prioritizing values associated with measured mistakes."""
    frequencies, values = Counter(), {}
    for row in _training(rows):
        if output:
            score = row.get("quality", row.get("score"))
            if score is None or score >= 1:
                continue
            source = row.get("actual", row.get("output"))
        else:
            source = row.get("input")
        for path, value in _scalars(source):
            key = (path, canonical(value))
            frequencies[key] += 1
            values[key] = value
    return [
        {
            "operator": "ge" if type(values[key]) in {int, float} else "eq",
            "source": "input#" + key[0],
            "value": values[key],
        }
        for key in sorted(frequencies, key=lambda key: (-frequencies[key], key))[:2]
    ]


def _predicate(gate, step):
    return {**gate, "source": step + "#" + gate["source"].split("#", 1)[1]}


def _operation(baseline, identity, successor, spec, **changes):
    # The helper accepts direct full-output baselines only: stage dependencies
    # from an arbitrary multi-step parent cannot be copied into another graph.
    data = baseline.steps[0].model_dump(mode="json")
    data.update(
        id=identity,
        next=successor,
        output_binding="stage",
        output_schema=spec.output_schema,
        **changes,
    )
    return Step.model_validate(data)


def _finish(spec, incoming):
    return [
        Step(
            id="joined",
            op="merge",
            incoming=incoming,
            output_schema=spec.output_schema,
            bind_call=spec.calls[0].id,
            next="result",
        ),
        Step(id="result", op="return", inputs=["joined#"]),
    ]


def templates(spec, plans, training_rows=(), observations=None, *, limit=8):
    """Return <=8 validated candidates from measured direct baselines, cheap first.

    ``observations`` maps each baseline plan digest to its training observations.
    Optional ``role`` defaults to training because callers pass the training cohort;
    explicitly marked development and confirmation evidence is always excluded.
    No synthetic confidence values or task-specific labels are introduced.
    """
    if not 0 <= limit <= 8:
        raise ValueError("conditional_candidate_limit")
    if len(spec.calls) != 1 or limit == 0:
        return []
    observations = observations or {}
    eligible, identities = [], set()
    for plan in plans:
        if len(plan.steps) != 1 or not _training(observations.get(plan.digest, [])):
            continue
        step = plan.steps[0]
        if (
            step.op not in LEARNED_OPS
            or step.call != spec.calls[0].id
            or step.over
            or step.inputs
            or step.output_binding != "call"
        ):
            continue
        if step.output_schema and step.output_schema != spec.output_schema:
            continue
        if step.model in identities:
            continue
        identities.add(step.model)
        eligible.append(plan)
    if len(eligible) < 2:
        return []
    cheap, strong = eligible[0], eligible[-1]
    cheap_gates = _gates(observations[cheap.digest], output=True)
    input_gates = _gates(training_rows)
    candidates = []

    def add(steps):
        try:
            plan = validate_program(
                Plan(version="function-plan-v5", steps=steps, fallback=True), spec
            )
        except ValueError:
            # A shape learned from an observed output may contradict the declared
            # schema. It is ineligible, not silently converted into a weaker type.
            return
        identity = digest(canonical_graph(plan))
        if identity not in {digest(canonical_graph(item)) for item in candidates}:
            candidates.append(plan)

    for gate in input_gates:
        add(
            [
                Step(
                    id="input_route",
                    op="branch",
                    predicate=gate,
                    true_next="strong",
                    false_next="cheap",
                ),
                _operation(cheap, "cheap", "joined", spec),
                _operation(strong, "strong", "joined", spec),
                *_finish(spec, {"cheap": "cheap#", "strong": "strong#"}),
            ]
        )
    for gate in cheap_gates:
        add(
            [
                _operation(cheap, "cheap_result", "gate", spec),
                Step(
                    id="gate",
                    op="branch",
                    predicate=_predicate(gate, "cheap_result"),
                    true_next="strong",
                    false_next="joined",
                ),
                _operation(strong, "strong", "joined", spec),
                *_finish(spec, {"gate": "cheap_result#", "strong": "strong#"}),
            ]
        )
    if len(eligible) >= 3 and cheap_gates:
        medium = eligible[1]
        medium_gates = _gates(observations[medium.digest], output=True)
        if medium_gates:
            gate, second = cheap_gates[0], medium_gates[0]
            add(
                [
                    _operation(cheap, "nested_cheap", "gate", spec),
                    Step(
                        id="gate",
                        op="branch",
                        predicate=_predicate(gate, "nested_cheap"),
                        true_next="medium",
                        false_next="joined",
                    ),
                    _operation(medium, "medium", "second_gate", spec),
                    Step(
                        id="second_gate",
                        op="branch",
                        predicate=_predicate(second, "medium"),
                        true_next="strong",
                        false_next="joined",
                    ),
                    _operation(strong, "strong", "joined", spec),
                    *_finish(
                        spec,
                        {"gate": "nested_cheap#", "second_gate": "medium#", "strong": "strong#"},
                    ),
                ]
            )
            # Validation is a real measured learned stage, not free self-reported
            # confidence: the reviewer receives the draft and original task.
            if medium.steps[0].op == "llm":
                add(
                    [
                        _operation(cheap, "validated", "review", spec),
                        _operation(
                            medium,
                            "review",
                            "review_gate",
                            spec,
                            inputs=["validated#"],
                            instruction_mode="append_instruction",
                            messages=None,
                            prompt=(
                                "Check the supplied draft against the original instructions "
                                "and evidence. "
                                "Return the corrected complete output contract."
                            ),
                        ),
                        Step(
                            id="review_gate",
                            op="branch",
                            predicate=_predicate(second, "review"),
                            true_next="strong",
                            false_next="joined",
                        ),
                        _operation(strong, "strong", "joined", spec),
                        *_finish(spec, {"review_gate": "review#", "strong": "strong#"}),
                    ]
                )
    return candidates[:limit]


# --------------------------------------------------------------------------
# conditional-generation-v2: typed, cross-fitted gates and measured route models.
# --------------------------------------------------------------------------


def _input_only(step):
    """References only the original inputs, so the step can be placed anywhere."""
    from .contracts import reference

    return all(reference(ref)[0] == "input" for ref in step.inputs)


def _step_key(step):
    return (step.model, step.op, canonical(step.config), step.prompt, tuple(step.inputs))


def direct_baselines(spec, plans):
    """Single-step learned plans over the original call and inputs, one per program.

    A step may read the original inputs directly (for example a bound-field view);
    it cannot depend on another stage.
    """
    eligible, identities = [], set()
    for plan in plans:
        if len(plan.steps) != 1:
            continue
        step = plan.steps[0]
        if (
            step.op not in LEARNED_OPS
            or step.call != spec.calls[0].id
            or step.over
            or not _input_only(step)
            or step.output_binding != "call"
            or (step.output_schema and step.output_schema != spec.output_schema)
        ):
            continue
        key = _step_key(step)
        if key in identities:
            continue
        identities.add(key)
        eligible.append(plan)
    return eligible


def _build(spec, steps):
    try:
        return validate_program(Plan(version="function-plan-v5", steps=steps, fallback=True), spec)
    except ValueError:
        return None


def templates_v2(spec, by_digest, gates):
    """Plans for admitted gates; lineage names the baselines they route between.

    Returns ``[(plan, provenance)]``. Every graph passes the public validator.
    """
    from seldon_runtime.conditional import Predicate

    result, seen = [], set()
    for gate in gates:
        cheap, strong = by_digest.get(gate["cheap"]), by_digest.get(gate["strong"])
        if cheap is None or strong is None:
            continue
        predicate = Predicate.model_validate(gate["predicate"])
        if gate["template"] == "input_route":
            steps = [
                Step(
                    id="input_route",
                    op="branch",
                    predicate=predicate,
                    true_next="strong",
                    false_next="cheap",
                ),
                _operation(cheap, "cheap", "joined", spec),
                _operation(strong, "strong", "joined", spec),
                *_finish(spec, {"cheap": "cheap#", "strong": "strong#"}),
            ]
        else:
            steps = [
                _operation(cheap, "cheap_result", "gate", spec),
                Step(
                    id="gate",
                    op="branch",
                    predicate=predicate,
                    true_next="strong",
                    false_next="joined",
                ),
                _operation(strong, "strong", "joined", spec),
                *_finish(spec, {"gate": "cheap_result#", "strong": "strong#"}),
            ]
        plan = _build(spec, steps)
        if plan is None:
            continue
        identity = digest(canonical_graph(plan))
        if identity in seen:
            continue
        seen.add(identity)
        result.append(
            (
                plan,
                {
                    "version": "conditional-generation-v2",
                    "template": gate["template"],
                    "predicate": gate["predicate"],
                    "routes": {"cheap": gate["cheap"], "strong": gate["strong"]},
                    "training": gate["training"],
                    "cross_fitted": gate.get("cross_fitted"),
                    "feature": gate.get("feature"),
                },
            )
        )
    return result[:8]


def route_baselines(plan, spec, plans):
    """The direct baselines a v5 plan routes between, matched by learned step."""
    baselines = direct_baselines(spec, plans)
    matched = {}
    for step in plan.steps:
        if step.op not in LEARNED_OPS:
            continue
        for baseline in baselines:
            if _step_key(baseline.steps[0]) == _step_key(step):
                matched[step.id] = baseline
                break
    return matched


def admission_rejection(plan, catalog, spec):
    """Q07: predicate eligibility applies to every admitted v5 plan, whatever wrote it."""
    from .feature_catalog import predicate_rejection

    if plan.version != "function-plan-v5":
        return None
    schemas = {
        step.id: step.output_schema or spec.output_schema
        for step in plan.steps
        if step.op in LEARNED_OPS
    }
    for step in plan.steps:
        if step.op == "branch" and step.predicate is not None:
            reason = predicate_rejection(step.predicate, catalog, output_schemas=schemas)
            if reason:
                return reason
    return None
