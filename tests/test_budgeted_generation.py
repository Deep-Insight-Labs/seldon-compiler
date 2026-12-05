"""Realistic long evidence never becomes an impossible synthetic-output floor."""

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from seldon_runtime.output_budget import resolve

from seldon_compiler.generation import FAMILIES, generate_native
from seldon_compiler.generation_planning import (
    ReceivedProviderError,
    build,
    received_disposition,
    request,
    validate,
)
from seldon_compiler.local_provider import ProviderCallError
from seldon_compiler.preparation import _generation_failure


def resolver(payload):
    return resolve(
        payload,
        SimpleNamespace(context_length=131072, max_output_tokens=8192),
        "bounded_8192",
        body=lambda value, target: value,
        estimator_for=lambda target: None,
    )


def training(spec, values):
    return SimpleNamespace(
        evaluation=SimpleNamespace(examples=[SimpleNamespace(input={"text": v}) for v in values])
    )


def test_training_median_fits_without_changing_genuine_long_evidence(function_spec):
    original = deepcopy(function_spec.model_dump())
    long = "real long document with many words " * 4000
    evidence = training(function_spec, ["small input", "medium input " * 15, long])
    plan = build(function_spec, evidence, resolver)
    validate(plan, function_spec)
    assert plan["task"]["inputs"] == {"text": "medium input " * 15}
    assert plan["estimated_output_tokens"] * 4 <= plan["output_tokens"] * 3
    assert evidence.evaluation.examples[-1].input["text"] == long
    assert function_spec.model_dump() == original
    payload = request(plan, count=plan["batch_size"], batch=0, seed=7)
    assert "at least" not in payload["messages"][0]["content"]
    assert long not in json.dumps(payload)
    assert "evaluation" not in plan["task"]
    assert resolver(payload)[2] == plan["output_tokens"]


def test_oversized_single_example_is_rejected_without_provider_io(function_spec):
    with pytest.raises(ValueError, match="generation_input_too_large"):
        build(
            function_spec,
            training(function_spec, ["many distinct words " * 3000]),
            resolver,
        )


@pytest.mark.parametrize(
    "field", ["source_digest", "exemplar_digest", "task", "estimated_output_tokens"]
)
def test_modified_frozen_plan_is_rejected(function_spec, field):
    plan = build(function_spec, training(function_spec, ["medium text"]), resolver)
    plan[field] = {} if field == "task" else 99999999
    with pytest.raises(ValueError, match="generation_plan_invalid"):
        validate(plan, function_spec)


class Provider:
    def __init__(self, failure=None):
        self.failure = failure
        self.calls = []

    async def call(self, model, payload, *, operation):
        self.calls.append((operation, payload))
        if ":generate:" not in operation:
            return {"duplicate_groups": []}
        body = json.loads(payload["messages"][1]["content"])
        if self.failure:
            self.failure(body)
        return {
            "examples": [
                {
                    "input": {"text": f"situation {body['batch']}-{i}"},
                    "family": FAMILIES[(body["batch"] + i) % len(FAMILIES)],
                    "group": str(i),
                }
                for i in range(body["count"])
            ]
        }


async def generate(spec, provider, reports, total=20):
    plan = build(spec, training(spec, ["medium text"]), resolver)

    async def report(value):
        reports.append(value)

    return await generate_native(
        spec,
        total,
        provider,
        report,
        run_id="budgeted-review",
        resolve_model=lambda: "generator",
        classify_failure=received_disposition,
        request_bytes=lambda p: len(json.dumps(p)),
        version="dataset-v6",
        generation_plan=plan,
        length_floor=100000,
    )


def test_fatal_sent_timeout_reports_completed_siblings_without_retry(function_spec):
    def fail(body):
        if body["batch"] == 0:
            raise TimeoutError("sent timeout")

    provider, reports = Provider(fail), []
    with pytest.raises(TimeoutError):
        asyncio.run(generate(function_spec, provider, reports))
    assert len(provider.calls) == 4
    assert reports[-1]["examples"] == 30
    assert reports[-1]["generation_failures"] == 0


def test_explicit_truncation_uses_smaller_new_batches(function_spec):
    def fail(body):
        if body["count"] > 2:
            raise ReceivedProviderError("provider_output_truncated")

    provider, reports = Provider(fail), []
    rows = asyncio.run(generate(function_spec, provider, reports, total=100))
    counts = [
        json.loads(payload["messages"][1]["content"])["count"]
        for operation, payload in provider.calls
        if ":generate:" in operation
    ]
    assert counts[:4] == [10] * 4
    assert 5 in counts and 2 in counts
    assert len(rows) == 100
    assert len({operation for operation, _ in provider.calls}) == len(provider.calls)


def test_http_recovery_never_replays_unknown_dispatch():
    assert (
        _generation_failure(
            ProviderCallError("provider_http_failed", dispatched=True, upstream_status=429)
        )
        == "transient"
    )
    assert (
        _generation_failure(
            ProviderCallError("provider_http_failed", dispatched=True, upstream_status=403)
        )
        == "fatal"
    )
    assert _generation_failure(ProviderCallError("provider_timeout", dispatched=True)) == "fatal"
    assert _generation_failure(ReceivedProviderError("provider_refusal")) == "refusal"


def test_single_row_truncation_stops_instead_of_spending_remaining_budget(
    function_spec,
):
    def fail(body):
        raise ReceivedProviderError("provider_output_truncated")

    provider, reports = Provider(fail), []
    with pytest.raises(ValueError, match="generation_input_too_large"):
        asyncio.run(generate(function_spec, provider, reports, total=100))
    counts = [
        json.loads(payload["messages"][1]["content"])["count"] for _, payload in provider.calls
    ]
    assert counts == [10] * 4 + [5] * 4 + [2] * 4 + [1] * 4
    assert reports[-1]["generated_attempts"] < 200


@pytest.mark.parametrize("version", ["future", "generation-plan-v4"])
def test_unknown_plan_versions_refuse_before_provider_io(function_spec, version):
    with pytest.raises(ValueError, match="generation_plan_invalid"):
        build(
            function_spec,
            function_spec,
            lambda _: pytest.fail("resolved unknown plan"),
            version=version,
        )
    plan = build(function_spec, function_spec, resolver)
    plan["version"] = version
    with pytest.raises(ValueError, match="generation_plan_invalid"):
        validate(plan, function_spec)
    with pytest.raises(ValueError, match="generation_plan_invalid"):
        request(plan, count=1, batch=0, seed=7)


@pytest.mark.parametrize(
    "version", ["generation-plan-v1", "generation-plan-v2", "generation-plan-v3"]
)
def test_retained_batch_group_labels_do_not_establish_scenario_identity(function_spec, version):
    from pathlib import Path

    from seldon_compiler.generation import input_identity, split_native

    evidence = json.loads(
        (Path(__file__).parent / "fixtures/generation_batch_group_evidence.json").read_text()
    )["batches"]
    assert all(len({row["group"] for row in batch["examples"]}) == 1 for batch in evidence)
    excluded_text = "My package arrived on time."
    paraphrase = "The food tasted wonderful and the service was superb."
    # Add one known semantic duplicate to the captured outputs. The actual audit
    # contract (two agreeing decisions) must remove it before any partition.
    evidence[1]["examples"][-1]["input"]["text"] = paraphrase
    calls, reports = [], []

    class RetainedProvider:
        async def call(self, model, payload, *, operation):
            calls.append(operation)
            if ":generate:" in operation:
                body = json.loads(payload["messages"][1]["content"])
                return deepcopy(evidence[body["batch"]])
            rows = json.loads(payload["messages"][1]["content"])
            assert excluded_text not in json.dumps(rows)
            first = next(
                r["index"]
                for r in rows
                if r["input"]["text"] == evidence[0]["examples"][0]["input"]["text"]
            )
            duplicate = next(r["index"] for r in rows if r["input"]["text"] == paraphrase)
            return {"duplicate_groups": [[first, duplicate]]}

    async def run():
        async def report(value):
            reports.append(value)

        return await generate_native(
            function_spec,
            10,
            RetainedProvider(),
            report,
            run_id="retained-evidence",
            resolve_model=lambda: "generator",
            classify_failure=lambda _: "fatal",
            request_bytes=lambda p: len(json.dumps(p)),
            version="dataset-v6",
            sampling_seed=7,
            generation_plan=build(function_spec, function_spec, resolver, version=version),
            excluded=[
                {
                    "input": {"text": excluded_text},
                    "group": "heldout",
                    "family": "ordinary",
                }
            ],
            private_exclusions=True,
        )

    if version == "generation-plan-v1":
        with pytest.raises(ValueError, match="insufficient_evidence"):
            asyncio.run(run())
        assert len(calls) == 2 and not any(":audit:" in call for call in calls)
        return
    rows = asyncio.run(run())
    assert len(rows) == len({row["group"] for row in rows}) == 10
    assert len({input_identity(row["input"]) for row in rows}) == 10
    assert all(row["input"]["text"] not in {paraphrase, excluded_text} for row in rows)
    assert len([call for call in calls if ":audit:" in call]) == 2
    assert reports[-1]["dataset_audit"]["0"]["removed_rows"] == 1
    partitions = split_native(rows, (5, 5, 0, 0, 0), 7, version="dataset-v6")
    assert not ({row["group"] for row in partitions[0]} & {row["group"] for row in partitions[1]})
    assert asyncio.run(run()) == rows


@pytest.mark.parametrize("version", ["generation-plan-v1", "generation-plan-v2"])
def test_frozen_generation_versions_keep_request_bytes(function_spec, version):
    from pathlib import Path

    from seldon_compiler.contracts import canonical

    golden = json.loads(
        (Path(__file__).parent / f"fixtures/generation_plan_{version[-2:]}.json").read_text()
    )
    plan = build(function_spec, function_spec, resolver, version=version)
    assert canonical(plan) == canonical(golden["plan"])
    assert canonical(request(plan, count=plan["batch_size"], batch=3, seed=7)) == canonical(
        golden["request"]
    )


def test_v3_preserves_v2_generation_envelope_and_group_semantics(function_spec):
    plans = [
        build(function_spec, function_spec, resolver, version=version)
        for version in ("generation-plan-v2", "generation-plan-v3")
    ]
    assert request(plans[0], count=2, batch=3, seed=7) == request(
        plans[1], count=2, batch=3, seed=7
    )


class DurableTruncation(ValueError):
    """Hosted replay reconstructs explicit facts instead of the local error class."""

    code = "provider_output_truncated"
    execution_terminal = True
    dispatch_certainty = "dispatched"
    accounting_state = "settled"


class OutlierProvider(Provider):
    def __init__(self, *, second=False, persistent=False, error=ReceivedProviderError):
        self.second = second
        self.persistent = persistent
        self.error = error
        self.successful_inputs = []
        super().__init__(self.fail)

    def fail(self, body):
        # Mirrors the production snapshot: batch 3, then singletons; the first
        # singleton outlier leaves 78 accepted, 88 attempted, four failures.
        if body["batch"] in ({0, 1, 2, 79, 80} if self.second else {0, 1, 2, 79}) or (
            self.persistent and body["batch"] >= 4 and body["batch"] % 4 != 0
        ):
            if self.error is ReceivedProviderError:
                raise self.error("provider_output_truncated", accounting_state="settled")
            raise self.error("provider_output_truncated")
        self.successful_inputs.extend(
            {"text": f"situation {body['batch']}-{i}"} for i in range(body["count"])
        )


async def observed_outlier_generation(spec, provider, reports, version):
    plan = build(spec, training(spec, ["evidence " * 1700]), resolver, version=version)
    assert (plan["batch_size"], plan["output_tokens"]) == (3, 8192)

    async def report(value):
        reports.append(value)

    return await generate_native(
        spec,
        80,
        provider,
        report,
        run_id="observed-singleton-outlier",
        resolve_model=lambda: "generator",
        classify_failure=lambda value: (
            "transient" if isinstance(value, DurableTruncation) else received_disposition(value)
        ),
        request_bytes=lambda p: len(json.dumps(p)),
        version="dataset-v6",
        minimum_total=80,
        generation_plan=plan,
    )


@pytest.mark.parametrize("version", ["generation-plan-v1", "generation-plan-v2"])
def test_frozen_singleton_policy_retains_observed_fatal_failure(function_spec, version):
    provider, reports = OutlierProvider(), []
    with pytest.raises(ValueError, match="generation_input_too_large"):
        asyncio.run(observed_outlier_generation(function_spec, provider, reports, version))
    assert reports[-1]["examples"] == 78
    assert reports[-1]["generated_attempts"] == 88
    assert reports[-1]["generation_failures"] == 4
    assert "generation_singleton_replacements" not in reports[-1]
    assert len(provider.calls) == 80


@pytest.mark.parametrize("error", [ReceivedProviderError, DurableTruncation])
def test_v3_replaces_one_settled_outlier_without_losing_78_good_rows(function_spec, error):
    provider, reports = OutlierProvider(error=error), []
    rows = asyncio.run(
        observed_outlier_generation(function_spec, provider, reports, "generation-plan-v3")
    )
    before = next(r for r in reports if r.get("generated_attempts") == 88)
    assert before["examples"] == 78 and before["generation_failures"] == 4
    assert before["generation_singleton_replacements"] == 1
    assert len(rows) == len({r["group"] for r in rows}) == 80
    assert all(value in [r["input"] for r in rows] for value in provider.successful_inputs[:78])
    generated = [(op, p) for op, p in provider.calls if ":generate:" in op]
    assert len({op for op, _ in provider.calls}) == len(provider.calls)
    assert all(p["max_tokens"] == 8192 for _, p in generated)
    assert all(json.loads(p["messages"][1]["content"])["count"] == 1 for _, p in generated[4:])
    assert max(r.get("generated_attempts", 0) for r in reports) <= 160


def test_v3_repeated_settled_singletons_replenish_without_discarding_siblings(function_spec):
    provider, reports = OutlierProvider(second=True, error=DurableTruncation), []
    rows = asyncio.run(
        observed_outlier_generation(function_spec, provider, reports, "generation-plan-v3")
    )
    retained = next(r for r in reports if r.get("generated_attempts") == 92)
    assert retained["examples"] == 81
    assert retained["generation_failures"] == 5
    assert retained["generation_singleton_replacements"] == 2
    assert len(rows) == 80
    assert all(value in [r["input"] for r in rows] for value in provider.successful_inputs[:78])
    assert max(r.get("generated_attempts", 0) for r in reports) <= 160
    assert len({op for op, _ in provider.calls}) == len(provider.calls)


def test_v3_persistent_settled_truncations_stop_at_existing_attempt_bound(function_spec):
    provider, reports = OutlierProvider(persistent=True, error=DurableTruncation), []
    with pytest.raises(ValueError, match="insufficient_evidence"):
        asyncio.run(
            observed_outlier_generation(function_spec, provider, reports, "generation-plan-v3")
        )
    # A valid sibling in each wave avoids the earlier stagnation stop and proves
    # the unchanged 2x bound also limits repeatedly truncated fresh examples.
    assert reports[-1]["generated_attempts"] == 160
    assert reports[-1]["examples"] < 80
    assert reports[-1]["generation_singleton_replacements"] > 2
    assert len({op for op, _ in provider.calls}) == len(provider.calls)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("accounting_state", "unknown"),
        ("execution_terminal", False),
        ("dispatch_certainty", "unknown"),
    ],
)
def test_v3_does_not_replace_unproven_singleton_outcomes(function_spec, field, value):
    class UnprovenTruncation(DurableTruncation):
        pass

    setattr(UnprovenTruncation, field, value)
    provider, reports = OutlierProvider(error=UnprovenTruncation), []
    with pytest.raises(ValueError, match="generation_input_too_large"):
        asyncio.run(
            observed_outlier_generation(function_spec, provider, reports, "generation-plan-v3")
        )
    assert reports[-1]["generated_attempts"] == 88
    assert reports[-1]["examples"] == 78
    assert reports[-1]["generation_singleton_replacements"] == 0
