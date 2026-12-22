"""native-kernels-v1: propagation twins, described choices, identity and export pins."""

import json
from pathlib import Path

import pytest
from recipe_cases import recipe_case
from seldon_runtime.artifact import requires_dev6_reader
from seldon_runtime.program_validation import validate_program

from seldon_compiler.compile_contract import FrozenSemantics
from seldon_compiler.components import registry
from seldon_compiler.construction import option_descriptions
from seldon_compiler.contracts import FunctionSpec
from seldon_compiler.recipes import predefined


def _choice_spec(system):
    return FunctionSpec.model_validate(
        {
            "calls": [
                {
                    "id": "task",
                    "model": "reference",
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": "{{text}}"},
                    ],
                }
            ],
            "inputs": {"text": "thread"},
            "bindings": [
                {
                    "call": "task",
                    "message": 1,
                    "placeholder": "{{text}}",
                    "source": "input#/text",
                }
            ],
            "output_schema": {
                "type": "object",
                "properties": {
                    "decision": {
                        "type": "string",
                        "enum": ["retain", "exclude", "review"],
                    },
                    "urgent": {"type": "boolean"},
                },
                "required": ["decision", "urgent"],
                "additionalProperties": False,
            },
        }
    )


def test_default_recipes_are_unchanged_without_the_flag():
    for kind in ("decomposition", "spans", "chunking"):
        case = recipe_case(kind)
        expected = json.loads(Path(__file__).with_name("recipe_goldens.json").read_text())[kind]
        assert [p.digest for p in predefined(**case, native_kernels=None)] == expected


def test_span_recipes_add_propagation_twins_for_native_spans_only():
    case = recipe_case("spans")
    base = predefined(**case)
    plans = predefined(**case, native_kernels="native-kernels-v1")
    propagated = [p for p in plans if any(s.op == "propagate_spans" for s in p.steps)]
    assert len(propagated) == 2
    assert {
        next(s for s in p.steps if s.op == "propagate_spans").config["parts"] for p in propagated
    } == {
        False,
        True,
    }
    for plan in propagated:
        validate_program(plan, case["spec"])
        assert plan.steps[0].op == "extract" and plan.steps[0].config["mode"] == "spans"
        assert requires_dev6_reader(plan)
    # Every historical candidate is still present, in its original order.
    assert [p.digest for p in plans if p not in propagated] == [p.digest for p in base]


def test_described_choice_variant_reads_label_lines_and_json_policy():
    system = "Apply this policy. " + json.dumps(
        {
            "retain": "No supported exclusion applies.",
            "review": "The context is incomplete.",
            "exclude": {
                "credential": "A real password.",
                "trade_secret": "A secret process.",
            },
        }
    )
    spec = _choice_spec(system)
    descriptions = option_descriptions(
        [m.model_dump() for m in spec.calls[0].messages], spec.output_schema
    )
    assert descriptions["decision"]["retain"] == "No supported exclusion applies."
    assert (
        descriptions["decision"]["exclude"]
        == "credential: A real password.; trade_secret: A secret process."
    )
    assert "urgent" not in descriptions  # booleans are not described from enum definitions
    primitives = [{"kind": "choice", "model": "jev", "answers": ["choice", "boolean"]}]
    plans = predefined(spec, [], primitives, native_kernels="native-kernels-v1")
    described = [
        p
        for p in plans
        if p.steps[0].op == "choice"
        and "descriptions" in p.steps[0].config["questions"]["decision"]
    ]
    assert len(described) == 1
    assert requires_dev6_reader(described[0])
    assert not predefined(spec, [], primitives, native_kernels=None) == plans


def test_partial_definitions_fall_back_to_the_label_name():
    spec = _choice_spec("retain: Nothing restricted.\nreview: Unclear evidence.")
    descriptions = option_descriptions(
        [m.model_dump() for m in spec.calls[0].messages], spec.output_schema
    )
    assert descriptions == {
        "decision": {
            "retain": "Nothing restricted",
            "exclude": "exclude",
            "review": "Unclear evidence",
        }
    }
    assert option_descriptions([{"content": "no definitions here"}], spec.output_schema) == {}


def test_semantic_flag_preserves_request_identity_when_unset():
    assert "native_kernels" not in FrozenSemantics().model_dump(mode="json")
    assert FrozenSemantics(native_kernels="native-kernels-v1").model_dump(mode="json")[
        "native_kernels"
    ] == ("native-kernels-v1")
    with pytest.raises(ValueError):
        FrozenSemantics(native_kernels="native-kernels-v0")


def test_planner_registries_never_advertise_native_kernels():
    for version in (None, "semantic-components-v5", "semantic-components-v7"):
        ops = {c["operator"] for c in registry([], [], version=version)["components"]}
        assert "propagate_spans" not in ops


def test_decomposed_recipe_gets_a_described_decision_stage():
    system = "Policy " + json.dumps(
        {"retain": "Nothing restricted.", "review": "Unclear.", "exclude": "Restricted."}
    )
    spec = FunctionSpec.model_validate(
        {
            **_choice_spec(system).model_dump(mode="json"),
            "output_schema": {
                "type": "object",
                "properties": {
                    "decision": {"type": "string", "enum": ["retain", "exclude", "review"]},
                    "evidence": {"type": "string"},
                },
                "required": ["decision", "evidence"],
                "additionalProperties": False,
            },
        }
    )
    primitives = [{"kind": "choice", "model": "jev", "answers": ["choice"]}]
    off = predefined(spec, ["nano"], primitives)
    on = predefined(spec, ["nano"], primitives, native_kernels="native-kernels-v1")
    described = [p for p in on if p not in off]
    assert len(described) == 1 and len(described[0].steps) == 3
    question = described[0].steps[0].config["questions"]["decision"]
    assert question["descriptions"] == {
        "retain": "Nothing restricted.",
        "exclude": "Restricted.",
        "review": "Unclear.",
    }
    validate_program(described[0], spec)


def test_local_native_primitives_build_a_proposal_registry():
    from seldon_compiler.frozen_options import SPECIALIST_FEEDBACK_ADMISSION
    from seldon_compiler.local_models import LocalModel
    from seldon_compiler.preparation import candidate_primitives

    jev = LocalModel(
        id="jev",
        upstream_model="jev-1.13.0",
        endpoint="https://api.typesafe.ai/v1/systemone",
        protocol="system_one",
        capabilities=("choice",),
        native_modes=("legacy",),
        native_answers=("choice",),
        context_length=32768,
        max_output_tokens=2048,
        revision="operator-revision",
    )
    primitives = candidate_primitives(["jev"], {"jev": jev})
    assert primitives[0]["qualified_pin"] == "operator-revision"
    entries = registry(["nano"], primitives, version=SPECIALIST_FEEDBACK_ADMISSION["registry"])
    assert any(c.get("qualified_pin") == "operator-revision" for c in entries["components"])


def test_chunk_fit_ignores_templates_the_schema_cannot_express():
    """A records template for a span schema is inapplicable, not evidence of overflow."""
    from seldon_runtime.output_budget import MARKER

    from seldon_compiler.context_fit import ChunkFit, corpus_rows
    from seldon_compiler.local_models import LocalModel
    from seldon_compiler.local_provider import prepare_invocation

    gliner = LocalModel(
        id="custom-extract",
        upstream_model="fastino/gliner2.5-multi-v1",
        endpoint="https://api.fastino.ai/v1/chat/completions",
        protocol="fastino_gliner",
        capabilities=("extract",),
        native_modes=("legacy", "spans", "records"),
        context_length=4096,
        max_output_tokens=4096,
        revision="operator-revision",
    )

    def resolve_payload(payload, target, policy):
        _, bounded, limit = prepare_invocation(target, {MARKER: policy, **payload})
        return bounded, 0, limit

    case = recipe_case("spans")
    spec = FunctionSpec.model_validate(
        {**case["spec"].model_dump(mode="json"), "output_token_policy": "bounded_8192"}
    )
    fit = ChunkFit(
        {"custom-extract": gliner},
        "bounded_8192",
        corpus_rows(spec),
        resolve_payload=resolve_payload,
    )
    primitives = [{"kind": "extract", "model": "custom-extract", "modes": ["spans", "records"]}]
    assert fit.admissible_primitives(spec, primitives) == primitives


def test_equal_cost_candidates_rank_by_measured_quality():
    """Cost objective: a tie on cost and latency must not fall through to the digest.

    Phase B: two GLiNER programs cost the same per request; the one with span F1
    1.0 lost to one with 0.97 because ``"365e" < "4733"``.
    """
    from seldon_compiler.contracts import Policy
    from seldon_compiler.search import Measurement, objective_rank

    # Real p95 latencies differ by noise (5.7 s vs 6.1 s here), so quality must
    # precede latency for the cost objective.
    weaker = Measurement("365e", 0.97, 0.000002, 5000.0, 34, 16)
    stronger = Measurement("4733", 1.0, 0.000002, 6100.0, 34, 16)
    policy = Policy(objective="cost")
    assert sorted([weaker, stronger], key=lambda r: objective_rank(r, policy))[0] is stronger
    # Cost still decides first; quality only breaks ties.
    cheaper = Measurement("ffff", 0.5, 0.000001, 5000.0, 34, 16)
    assert sorted([stronger, cheaper], key=lambda r: objective_rank(r, policy))[0] is cheaper
    latency = Policy(objective="latency")
    faster = Measurement("aaaa", 0.9, 0.000002, 4000.0, 34, 16)
    assert sorted([stronger, faster], key=lambda r: objective_rank(r, latency))[0] is faster
    better = Measurement("zzzz", 0.97, 0.000002, 4000.0, 34, 16)
    assert sorted([better, faster], key=lambda r: objective_rank(r, latency))[0] is better
