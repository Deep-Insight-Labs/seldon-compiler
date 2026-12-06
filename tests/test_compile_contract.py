"""Public compilation input is versioned and contains no platform state."""

import pytest
from provider_cases import model, policy
from pydantic import ValidationError

from seldon_compiler.compile_contract import (
    CompileRequest,
    LocalConfiguration,
    validate_configuration,
)


def request(function_spec, **changes):
    return CompileRequest.model_validate(
        {
            "version": "compiler-request-v1",
            "spec": function_spec.model_dump()
            | {"calls": [c.model_dump() | {"max_tokens": 64} for c in function_spec.calls]},
            "preferences": {"objective": "quality"},
            "limits": {
                "max_calls": 1000,
                "max_output_tokens": 1000000,
                "max_seconds": 300,
                "max_concurrency": 4,
            },
            "roles": {
                "candidates": ["custom"],
                "construction": "custom",
                "reflection": "custom",
                "generation": "custom",
            },
            **changes,
        }
    )


def configuration():
    endpoint = "https://inference.example/v1/chat/completions"
    candidate = model(endpoint)
    return LocalConfiguration(
        models=(candidate, candidate.model_copy(update={"id": "reference"})),
        network=policy(endpoint),
    )


def test_new_request_freezes_current_semantics(function_spec):
    value = request(function_spec)
    assert value.semantics.optimizer_contract_version == "optimizer-correctness-v8"
    assert value.semantics.selection_contract == "report-selection-v2"
    assert value.dataset.training_target == 160
    assert value.dataset.training_minimum == 32
    validate_configuration(value, configuration())


@pytest.mark.parametrize(
    "preferences",
    [
        {"objective": "cost"},
        {"objective": "quality", "max_cost_per_1000": 1},
        {"objective": "latency", "max_cost_ratio": 0.8},
    ],
)
def test_unknown_priced_cost_objectives_rejected_before_calls(function_spec, preferences):
    value = request(function_spec, preferences=preferences)
    with pytest.raises(ValueError, match="price_required"):
        validate_configuration(value, configuration())


def test_missing_explicit_model_and_unsupported_versions_are_rejected(function_spec):
    value = request(function_spec)
    with pytest.raises(ValueError, match="model_not_configured"):
        validate_configuration(value, configuration().model_copy(update={"models": ()}))
    for change in (
        {"version": "future"},
        {"semantics": {"optimizer_contract_version": "future"}},
        {"workspace_id": "private"},
        {"dataset": {"training_target": 2}},
    ):
        with pytest.raises(ValidationError):
            request(function_spec, **change)


def test_model_configuration_refuses_duplicate_ids(function_spec):
    config = configuration()
    with pytest.raises(ValidationError):
        LocalConfiguration(models=(config.models[0], config.models[0]), network=config.network)


@pytest.mark.parametrize("mode", ["rubric", "criteria"])
def test_known_semantic_evaluation_requires_explicit_judge_before_execution(function_spec, mode):
    spec = function_spec.model_dump()
    if mode == "rubric":
        spec.update(
            evaluator="rubric",
            rubric={
                "judge_model": "reference",
                "criteria": ["Follow instructions"],
                "checks": [],
            },
        )
    else:
        spec["evaluation"] = {
            "instructions": "Evaluate the answer",
            "criteria": ["Follow instructions"],
            "checks": [],
        }
    value = request(
        function_spec,
        spec=spec | {"calls": [c.model_dump() | {"max_tokens": 64} for c in function_spec.calls]},
    )
    with pytest.raises(ValueError, match="judge_model_required"):
        validate_configuration(value, configuration())


@pytest.mark.parametrize("role", ["generation", "evaluator"])
def test_required_preparation_roles_fail_validation_before_dispatch(function_spec, role):
    value = request(function_spec)
    raw = value.model_dump(mode="json")
    if role == "generation":
        raw["roles"]["generation"] = None
    else:
        raw["spec"]["evaluation_pending"] = True
    with pytest.raises(
        ValueError,
        match="generation_model_required" if role == "generation" else "evaluation_model_required",
    ):
        validate_configuration(CompileRequest.model_validate(raw), configuration())


@pytest.mark.parametrize(
    "role",
    ["reference", "generation", "construction", "reflection", "judge", "evaluator"],
)
def test_native_models_cannot_fill_chat_roles(function_spec, role):
    from test_native_journey import native_case

    requested, configured = native_case(function_spec, "https://inference.example/native", "choice")
    raw = requested.model_dump(mode="json")
    if role == "reference":
        raw["spec"]["calls"][0]["model"] = "native"
    else:
        raw["roles"][role] = "native"
    with pytest.raises(ValueError, match="role_requires_chat_model"):
        validate_configuration(CompileRequest.model_validate(raw), configured)


def test_generation_plan_version_preserves_historical_request_identity(function_spec):
    from seldon_compiler.contracts import canonical, digest

    fresh = request(function_spec)
    assert fresh.semantics.generation_plan_version == "generation-plan-v3"
    assert (
        fresh.model_dump(mode="json")["semantics"]["generation_plan_version"]
        == "generation-plan-v3"
    )
    historical = fresh.model_dump(mode="json")
    historical["semantics"].pop("generation_plan_version")
    assert historical["semantics"].pop("task_proof_policy") == "best-effort-v1"
    restored = CompileRequest.model_validate(historical)
    assert restored.semantics.generation_plan_version is None
    assert restored.semantics.task_proof_policy is None
    assert canonical(restored.model_dump(mode="json")) == canonical(historical)
    assert digest(restored.model_dump(mode="json")) == digest(historical)
    assert (
        CompileRequest.model_validate(fresh.model_dump()).semantics.generation_plan_version
        == "generation-plan-v3"
    )
    for version in ("generation-plan-v1", "generation-plan-v2", "generation-plan-v3"):
        explicit = request(function_spec, semantics={"generation_plan_version": version})
        serialized = explicit.model_dump(mode="json")
        assert (
            CompileRequest.model_validate(serialized).semantics.generation_plan_version == version
        )
        assert canonical(
            CompileRequest.model_validate(serialized).model_dump(mode="json")
        ) == canonical(serialized)
    with pytest.raises(ValidationError):
        request(function_spec, semantics={"generation_plan_version": "future"})
