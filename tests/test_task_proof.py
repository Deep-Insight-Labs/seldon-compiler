"""Best-effort proof changes counts, never generation or semantic audit decisions."""

import asyncio
import json

import pytest
from test_budgeted_generation import Provider, resolver, training
from test_compile_contract import configuration, request

from seldon_compiler.compile_contract import CompileRequest
from seldon_compiler.contracts import digest
from seldon_compiler.datasets import partition
from seldon_compiler.frozen_options import optimizer_contract
from seldon_compiler.generation import generate_native, split_native
from seldon_compiler.generation_planning import build, received_disposition
from seldon_compiler.local_provider import LocalProvider
from seldon_compiler.local_state import LocalRunStore
from seldon_compiler.local_transport import LocalTransport
from seldon_compiler.preparation import prepare
from seldon_compiler.task_proof import (
    POLICY,
    adjust_sizes,
    effective_policy,
    summary,
    validate_policy,
)


class AuditProvider(Provider):
    def __init__(self, *, malformed=False):
        super().__init__()
        self.malformed = malformed
        self.requested = 0

    async def call(self, model, payload, *, operation):
        if ":generate:" in operation:
            result = await super().call(model, payload, operation=operation)
            body = json.loads(payload["messages"][1]["content"])
            # Discard 15 schema-invalid rows under the unchanged producer filter.
            for i, row in enumerate(result["examples"]):
                if 100 <= self.requested + i < 115:
                    row["input"] = {"text": 7}
            self.requested += body["count"]
            return result
        self.calls.append((operation, payload))
        if self.malformed:
            return {"duplicate_groups": "invalid"}
        # Two independently supplied, agreeing audits retain 44 then 75.
        stop = 57 if ":audit:0" in operation else 58
        start = 1 if ":audit:0" in operation else 44
        return {"duplicate_groups": [[0, i] for i in range(start, stop)]}


async def run_generation(spec, provider, reports, *, policy=POLICY, total=80):
    async def report(value):
        reports.append(value)

    plan = build(spec, training(spec, ["medium text"]), resolver)
    return await generate_native(
        spec,
        total,
        provider,
        report,
        run_id="proof-contract",
        resolve_model=lambda: "generator",
        classify_failure=received_disposition,
        request_bytes=lambda p: len(json.dumps(p)),
        version="dataset-v6",
        generation_plan=plan,
        task_proof_policy=policy,
        concurrency=1,
        length_floor=100000,
    )


def test_best_effort_preserves_actual_audit_and_dispatch_sequence(function_spec):
    strict, best = AuditProvider(), AuditProvider()
    strict_reports, reports = [], []
    with pytest.raises(ValueError, match="insufficient_evidence"):
        asyncio.run(run_generation(function_spec, strict, strict_reports, policy=None))
    rows = asyncio.run(run_generation(function_spec, best, reports))
    assert best.calls == strict.calls
    audits = [v["dataset_audit"] for v in reports if "dataset_audit" in v][-1]
    assert [(v["input_rows"], v["retained_rows"]) for v in audits.values()] == [(100, 44), (89, 75)]
    assert len(rows) == 75
    assert reports[-1]["examples"] == 75
    assert reports[-1]["task_proof"] == summary(80, 75, stop_reason="generation_limit")
    assert max(v.get("generated_attempts", 0) for v in reports) == 160
    assert len({r["group"] for r in rows}) == 75
    assert all(len(r["input"]["text"]) < 100000 for r in rows)


def test_malformed_audit_never_becomes_partial_success(function_spec):
    with pytest.raises(ValueError, match="insufficient_evidence"):
        asyncio.run(run_generation(function_spec, AuditProvider(malformed=True), []))


@pytest.mark.parametrize("count", [1, 2, 3, 4, 75, 80])
def test_only_final_only_labeled_proofs_relax_family_partition(count):
    sizes = [0, 0, 0, 0, 80]
    assert effective_policy(POLICY, sizes, labeled=True) == POLICY
    assert effective_policy(POLICY, sizes, labeled=False) is None
    assert effective_policy(POLICY, [1, 0, 0, 0, 80], labeled=True) is None
    rows = [
        {"input": {"text": str(i)}, "family": "ordinary", "group": str(i)} for i in range(count)
    ]
    adjusted = adjust_sizes(sizes, count, policy=POLICY)
    assert len(partition(rows, adjusted, 7, exact=True)[4]) == count
    if count < 5:
        with pytest.raises(ValueError, match="insufficient_evidence"):
            split_native(rows, adjusted, 7, version="dataset-v6", exact=True)
    assert adjust_sizes(sizes, count, policy=None) == sizes


def test_unknown_policy_fails_before_dispatch():
    with pytest.raises(ValueError, match="task_proof_policy_unsupported"):
        validate_policy("future")
    with pytest.raises(ValueError, match="task_proof_policy_unsupported"):
        optimizer_contract({"budgets": {"task_proof_policy": "future"}})
    with pytest.raises(ValueError, match="task_proof_invalid"):
        adjust_sizes([0, 0, 0, 0, 80], 0, policy=POLICY)


def labeled_request(function_spec):
    raw = request(function_spec).model_dump(mode="json")
    raw["roles"]["judge"] = "custom"
    raw["spec"]["evaluation"] = {
        "instructions": "Read the classification.",
        "criteria": ["Classify"],
        "metric": "binary_f1",
        "positive_label": True,
        "negative_label": False,
        "prediction_path": "/answer",
        "examples": [
            {
                "input": {"text": f"label {role}-{i}"},
                "expected": bool(i % 2),
                "group": f"{role}-{i}",
                "role": role,
            }
            for role, count in [("training", 32), ("development", 20), ("confirmation", 12)]
            for i in range(count)
        ],
    }
    raw["spec"]["output_schema"] = {
        "type": "object",
        "properties": {"answer": {"type": "boolean"}},
        "required": ["answer"],
    }
    return CompileRequest.model_validate(raw)


@pytest.mark.parametrize("count", [1, 4, 75])
def test_preparation_checkpoint_freezes_actual_proof_not_labeled_total(
    tmp_path, function_spec, monkeypatch, count
):
    value = labeled_request(function_spec)
    calls = []

    async def generated(spec, total, transport, report, **kwargs):
        calls.append(kwargs)
        assert total == 80 and kwargs["task_proof_policy"] == POLICY
        assert kwargs["minimum_total"] is None
        await report(
            {
                "generated_attempts": total,
                "task_proof": summary(80, count, stop_reason="generation_limit"),
            }
        )
        return [
            {"input": {"text": f"generated {i}"}, "family": "ordinary", "group": f"g{i}"}
            for i in range(count)
        ]

    monkeypatch.setattr("seldon_compiler.preparation.generate_native", generated)

    async def scenario():
        config = configuration()
        provider = LocalProvider(
            [
                m.model_copy(update={"context_length": 131072, "max_output_tokens": 8192})
                for m in config.models
            ],
            config.network,
        )
        identity = digest(value.model_dump(mode="json"))
        for _ in range(2):
            async with LocalRunStore(
                tmp_path / "proof", identity=identity, limits=value.limits
            ) as state:
                prepared = await prepare(value, LocalTransport(provider, state), state)
                assert len(prepared.final) == count + 12
                assert prepared.task_proof == summary(80, count, stop_reason="generation_limit")
                saved = await state.checkpoint("prepared_dataset:v1:" + identity)
                assert saved["sizes"] == [0, 0, 0, 0, count]
                assert saved["task_proof"]["retained_rows"] == count
                assert (await state.usage()).calls == 0
        assert len(calls) == 1

    asyncio.run(scenario())


class PartialProvider(Provider):
    def __init__(self, valid=2, audit_error=None):
        super().__init__()
        self.valid, self.audit_error = valid, audit_error
        self.requested = 0

    async def call(self, model, payload, *, operation):
        if ":generate:" not in operation:
            self.calls.append((operation, payload))
            if self.audit_error:
                raise self.audit_error
            return {"duplicate_groups": []}
        result = await super().call(model, payload, operation=operation)
        for i, row in enumerate(result["examples"]):
            if self.requested + i >= self.valid:
                row["input"] = {"text": 7}
        self.requested += len(result["examples"])
        return result


def test_new_partial_siblings_are_audited_before_return(function_spec):
    provider, reports = PartialProvider(), []
    rows = asyncio.run(run_generation(function_spec, provider, reports, total=4))
    assert len(rows) == 2 and provider.requested == 8
    assert len([c for c in provider.calls if ":audit:" in c[0]]) == 2
    assert reports[-1]["task_proof"]["retained_rows"] == 2


def test_zero_valid_rows_fail_without_empty_semantic_audit(function_spec):
    provider, reports = PartialProvider(valid=0), []
    with pytest.raises(ValueError, match="insufficient_evidence"):
        asyncio.run(run_generation(function_spec, provider, reports, total=4))
    assert provider.requested == 8
    assert all(":generate:" in c[0] for c in provider.calls)
    assert reports[-1]["task_proof"]["retained_rows"] == 0


@pytest.mark.parametrize("failure", [TimeoutError("audit"), ValueError("insufficient_evidence")])
def test_partial_evidence_does_not_hide_audit_failure(function_spec, failure):
    provider, reports = PartialProvider(audit_error=failure), []
    with pytest.raises(type(failure), match=str(failure)):
        asyncio.run(run_generation(function_spec, provider, reports, total=4))
    assert len([c for c in provider.calls if ":audit:" in c[0]]) == 2
    assert not any("task_proof" in v for v in reports)


def test_partial_evidence_does_not_hide_ambiguous_generation_failure(function_spec):
    def failure(body):
        if body["batch"] == 1:
            raise TimeoutError("sent unknown")

    provider, reports = Provider(failure), []
    with pytest.raises(TimeoutError, match="sent unknown"):
        asyncio.run(run_generation(function_spec, provider, reports))
    assert not any("task_proof" in v for v in reports)
    assert not any(":audit:" in c[0] for c in provider.calls)


def test_policy_marker_is_optional_and_strict_historical_identity(function_spec):
    from seldon_compiler.contracts import canonical

    raw = request(function_spec).model_dump(mode="json")
    assert raw["semantics"].pop("task_proof_policy") == POLICY
    historical = CompileRequest.model_validate(raw)
    assert historical.semantics.task_proof_policy is None
    assert canonical(historical.model_dump(mode="json")) == canonical(raw)
    raw["semantics"]["task_proof_policy"] = "unknown"
    with pytest.raises(ValueError):
        CompileRequest.model_validate(raw)


def test_third_audit_returns_only_its_retained_subset(function_spec):
    class RoundProvider(Provider):
        async def call(self, model, payload, *, operation):
            if ":generate:" in operation:
                return await super().call(model, payload, operation=operation)
            self.calls.append((operation, payload))
            start = 1 if ":audit:0" in operation else 79
            return {"duplicate_groups": [[0, i] for i in range(start, start + 21)]}

    provider, reports = RoundProvider(), []
    rows = asyncio.run(run_generation(function_spec, provider, reports))
    assert len(rows) == 79
    assert len([c for c in provider.calls if ":audit:" in c[0]]) == 6
    assert reports[-1]["task_proof"] == summary(80, 79, stop_reason="round_limit")


def test_report_exposes_proof_count_separate_from_quality_rows(function_spec):
    from test_report_finalization import observed

    from seldon_compiler.report_finalization import (
        ReportOptions,
        build_alternative_reports,
    )
    from seldon_compiler.search import candidates

    _reference, candidate = candidates(function_spec, ["custom-small"])
    observations = observed([{"input": {"text": "a"}}])
    proof = summary(80, 75, stop_reason="generation_limit")
    for metadata in (None, proof):
        built = build_alternative_reports(
            function_spec,
            [candidate],
            {candidate.digest: observations},
            observations,
            options=ReportOptions(identity="proof", task_proof=metadata),
            pins={"reference": "ref", "custom-small": "candidate"},
            quality_reliable=True,
            provenance="held_out",
        )
        report = built.alternatives[0]["report"]
        if metadata is None:
            assert "task_proof" not in report
        else:
            assert report["task_proof"] == proof
            assert report["candidate"]["samples"] == 1
