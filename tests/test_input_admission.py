"""Input invariants reject bad preparation rows before workflow provider calls."""

import asyncio
import copy
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
from test_budgeted_generation import resolver
from test_compile_contract import configuration, request

from seldon_compiler.cli import main
from seldon_compiler.compile_contract import CompileRequest
from seldon_compiler.contracts import FunctionSpec, canonical, digest
from seldon_compiler.frozen_options import optimizer_contract
from seldon_compiler.generation import generate_native
from seldon_compiler.generation_planning import build
from seldon_compiler.input_admission import (
    POLICY,
    InputAdmissionError,
    inspect_input,
    summarize,
    validate_policy,
    validate_provided_inputs,
)
from seldon_compiler.local_provider import LocalProvider
from seldon_compiler.local_state import LocalRunStore
from seldon_compiler.local_transport import LocalTransport
from seldon_compiler.preparation import prepare


def checked_spec(function_spec):
    inputs = {
        "text": "Alice sample",
        "spans": [{"text": "Alice", "start": 0, "end": 5}],
        "candidates": [{"id": "c1"}],
        "refs": ["c1"],
        "candidate_count": 1,
        "expected_count": 1,
        "line_items": [{"amount": "0.40"}, {"amount": "0.80"}],
        "total": "1.20",
    }
    return FunctionSpec.model_validate(
        {
            **function_spec.model_dump(mode="json"),
            "inputs": inputs,
            "input_schema": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "spans": {"type": "array"},
                    "candidates": {"type": "array"},
                    "refs": {"type": "array"},
                    "candidate_count": {"type": "integer"},
                    "expected_count": {"type": "integer"},
                    "line_items": {"type": "array"},
                    "total": {"type": "string"},
                },
                "required": list(inputs),
                "additionalProperties": False,
            },
            "input_checks": {
                "version": "input-checks-v1",
                "checks": [
                    {
                        "id": "geometry",
                        "kind": "spans",
                        "source": "input#/text",
                        "items": "input#/spans",
                    },
                    {
                        "id": "ids",
                        "kind": "unique",
                        "items": "input#/candidates",
                        "key": "/id",
                    },
                    {
                        "id": "references",
                        "kind": "foreign_key",
                        "items": "input#/refs",
                        "target": "input#/candidates",
                        "target_key": "/id",
                    },
                    {
                        "id": "count",
                        "kind": "length",
                        "source": "input#/spans",
                        "expected": "input#/candidate_count",
                    },
                    {
                        "id": "counts_agree",
                        "kind": "compare",
                        "left": "input#/candidate_count",
                        "right": "input#/expected_count",
                    },
                    {
                        "id": "sum",
                        "kind": "decimal_total",
                        "items": "input#/line_items",
                        "amount": "/amount",
                        "total": "input#/total",
                    },
                ],
            },
        }
    )


@pytest.mark.parametrize(
    "change,check",
    [
        ({"spans": [{"text": "private-value", "start": 99, "end": 112}]}, "geometry"),
        ({"candidates": [{"id": "private-id"}, {"id": "private-id"}]}, "ids"),
        ({"refs": ["private-missing-key"]}, "references"),
        ({"candidate_count": 2}, "count"),
        ({"expected_count": 3}, "counts_agree"),
        ({"total": "999.99"}, "sum"),
        ({"text": 3}, "$schema"),
    ],
)
def test_provided_failures_identify_row_and_check_without_values(function_spec, change, check):
    spec = checked_spec(function_spec)
    invalid = {**copy.deepcopy(spec.inputs), **change}
    rows = [
        {"input": spec.inputs, "group": "valid"},
        {"input": invalid, "group": "bad"},
    ]
    with pytest.raises(InputAdmissionError) as caught:
        validate_provided_inputs(spec, rows, policy=POLICY)
    assert str(caught.value) == "provided_input_invalid"
    assert caught.value.detail["row_index"] == 1
    assert caught.value.detail["check_id"] == check
    assert "private" not in json.dumps(caught.value.detail)
    assert validate_provided_inputs(spec, rows, policy=None) is None


def test_provided_preflight_precedes_even_evaluator_inference(tmp_path, function_spec, monkeypatch):
    spec = checked_spec(function_spec)
    value = request(
        spec,
        dataset={"inputs": [{"input": {**spec.inputs, "total": "0"}, "group": "one"}]},
    )
    value = value.model_copy(
        update={"spec": value.spec.model_copy(update={"evaluation_pending": True})}
    )

    async def unexpected(*args, **kwargs):
        pytest.fail("input rejection must precede evaluator provider calls")

    monkeypatch.setattr("seldon_compiler.preparation.infer_evaluator", unexpected)
    with pytest.raises(InputAdmissionError):
        asyncio.run(prepare(value, SimpleNamespace(models={}), SimpleNamespace()))


def test_cli_validate_has_actionable_content_free_diagnostics(tmp_path, function_spec, capsys):
    spec = checked_spec(function_spec)
    value = request(
        spec,
        dataset={
            "inputs": [{"input": {**spec.inputs, "refs": ["private-secret"]}, "group": "one"}]
        },
    )
    requested, models = tmp_path / "request.json", tmp_path / "models.json"
    requested.write_text(value.model_dump_json())
    models.write_text(configuration().model_dump_json())
    assert main(["validate", "--request", str(requested), "--config", str(models)]) == 2
    output = capsys.readouterr()
    result = json.loads(output.out)
    assert result["error"] == "provided_input_invalid"
    assert result["detail"] == {
        "input_source": "dataset",
        "row_index": 0,
        "check_id": "references",
        "reason": "foreign_key_missing",
        "paths": ["input#/refs", "input#/candidates"],
    }
    assert "private-secret" not in output.out + output.err
    assert not (tmp_path / "run").exists()


def test_missing_binding_without_schema_is_rejected_before_evaluator_inference(
    function_spec, monkeypatch
):
    source = function_spec.model_copy(update={"input_schema": None, "evaluation_pending": True})
    value = request(source, dataset={"inputs": [{"input": {}, "group": "one"}]})

    async def unexpected(*args, **kwargs):
        pytest.fail("missing input binding reached paid evaluator inference")

    monkeypatch.setattr("seldon_compiler.preparation.infer_evaluator", unexpected)
    with pytest.raises(InputAdmissionError) as caught:
        asyncio.run(prepare(value, SimpleNamespace(models={}), SimpleNamespace()))
    assert caught.value.detail == {
        "input_source": "dataset",
        "row_index": 0,
        "check_id": "$bindings",
        "reason": "missing_binding",
        "paths": ["input#"],
    }


@pytest.mark.parametrize("input_policy", [None, POLICY])
def test_known_labeled_supplied_shortfall_precedes_inference_only_for_new_policy(
    function_spec, monkeypatch, input_policy
):
    from test_task_proof import labeled_request

    value = labeled_request(function_spec)
    raw = value.model_dump(mode="json")
    raw["spec"]["evaluation_pending"] = True
    raw["roles"]["evaluator"] = "custom"
    raw["dataset"]["inputs"] = [{"input": {"text": "unused supplied input"}, "group": "provided"}]
    raw["semantics"]["input_admission_policy"] = input_policy
    value = CompileRequest.model_validate(raw)
    callbacks = []

    async def infer(*args, **kwargs):
        callbacks.append(True)
        raise ValueError("evaluator_reached")

    monkeypatch.setattr("seldon_compiler.preparation.infer_evaluator", infer)
    with pytest.raises(
        ValueError, match="insufficient_evidence" if input_policy else "evaluator_reached"
    ):
        asyncio.run(prepare(value, SimpleNamespace(models={}), SimpleNamespace()))
    assert callbacks == ([] if input_policy else [True])


@pytest.mark.parametrize("bad_index", [1, 3], ids=["second-training", "confirmation"])
def test_all_labeled_input_rows_are_validated_before_evaluator_without_exposing_labels(
    function_spec, monkeypatch, bad_index
):
    spec = checked_spec(function_spec)
    examples = [
        {
            "input": {**copy.deepcopy(spec.inputs), "text": f"Alice labeled {i}"},
            "expected": {"category": "private-label-never-sent"},
            "group": f"label-{i}",
            "role": role,
        }
        for i, role in enumerate(["training", "training", "development", "confirmation"])
    ]
    examples[bad_index]["input"]["spans"][0]["start"] = 999
    source = FunctionSpec.model_validate(
        {
            **spec.model_dump(mode="json"),
            "evaluation_pending": True,
            "evaluation": {
                "instructions": "Evaluate category",
                "metric": "exact_match",
                "examples": examples,
            },
        }
    )
    value = request(source)

    async def infer(*args, **kwargs):
        pytest.fail("invalid labeled input or confirmation reached an evaluator provider")

    monkeypatch.setattr("seldon_compiler.preparation.infer_evaluator", infer)
    with pytest.raises(InputAdmissionError) as caught:
        asyncio.run(prepare(value, SimpleNamespace(models={}), SimpleNamespace()))
    assert caught.value.detail["input_source"] == "evaluation_examples"
    assert caught.value.detail["row_index"] == bad_index
    assert caught.value.detail["check_id"] == "geometry"
    assert "private-label" not in json.dumps(caught.value.detail)


def test_known_rubric_supplied_atomic_groups_fail_before_inference(function_spec, monkeypatch):
    source = FunctionSpec.model_validate(
        {**function_spec.model_dump(mode="json"), "evaluator": "rubric", "rubric": None}
    )
    rows = [
        {"input": {"text": f"unique provided {i}"}, "group": "one-atomic-group"} for i in range(280)
    ]
    value = request(source, dataset={"inputs": rows})

    async def infer(*args, **kwargs):
        pytest.fail("impossible group partition reached evaluator inference")

    monkeypatch.setattr("seldon_compiler.preparation.infer_evaluator", infer)
    with pytest.raises(ValueError, match="insufficient_evidence"):
        asyncio.run(prepare(value, SimpleNamespace(models={}), SimpleNamespace()))


def test_unknown_inferred_layout_is_partition_checked_after_resolution(function_spec, monkeypatch):
    source = function_spec.model_copy(update={"evaluation_pending": True})
    value = request(
        source, dataset={"inputs": [{"input": {"text": "unused input"}, "group": "one"}]}
    )
    value = value.model_copy(
        update={"roles": value.roles.model_copy(update={"evaluator": "custom"})}
    )
    callbacks = []

    async def infer(*args, **kwargs):
        callbacks.append(True)
        return {**source.model_dump(mode="json"), "evaluation_pending": False}

    class Store:
        async def checkpoint(self, *args):
            return None

    monkeypatch.setattr("seldon_compiler.preparation.infer_evaluator", infer)
    with pytest.raises(ValueError, match="insufficient_evidence"):
        asyncio.run(prepare(value, SimpleNamespace(models={}), Store()))
    assert callbacks == [True]


def test_provided_group_isolation_and_duplicate_scenario_diagnostics(function_spec):
    spec = checked_spec(function_spec)
    spec = spec.model_copy(
        update={
            "evaluation": SimpleNamespace(
                examples=[SimpleNamespace(group="held", input={**spec.inputs, "text": "different"})]
            )
        }
    )
    for rows, reason in [
        ([{"input": spec.inputs, "group": "held"}], "evaluation_group_overlap"),
        (
            [
                {"input": spec.inputs, "group": "a"},
                {"input": spec.inputs, "group": "b"},
            ],
            "duplicate_input",
        ),
        (
            [{"input": spec.inputs, "group": "a"}, {"input": spec.inputs, "group": "a"}],
            "duplicate_input",
        ),
        ([{"input": spec.inputs, "group": ""}], "group_required"),
    ]:
        with pytest.raises(InputAdmissionError) as caught:
            validate_provided_inputs(spec, rows, policy=POLICY)
        assert caught.value.detail["reason"] == reason


def test_distinct_related_inputs_can_share_a_group(function_spec):
    spec = checked_spec(function_spec)
    assert (
        validate_provided_inputs(
            spec,
            [
                {"input": spec.inputs, "group": "related"},
                {"input": {**spec.inputs, "text": "Alice another message"}, "group": "related"},
            ],
            policy=POLICY,
        )
        is None
    )


class Generated:
    def __init__(self, spec, *, all_invalid=False, malformed=False):
        self.spec, self.all_invalid, self.malformed = spec, all_invalid, malformed
        self.calls = []

    async def call(self, model, payload, *, operation):
        self.calls.append(operation)
        if ":generate:" not in operation:
            return {"duplicate_groups": []}
        body = json.loads(payload["messages"][1]["content"])
        rows = []
        for i in range(body["count"]):
            inputs = copy.deepcopy(self.spec.inputs)
            inputs["text"] = f"Alice source {body['batch']}-{i}"
            if self.all_invalid or i == 0:
                inputs["spans"][0]["start"] = 999
            rows.append({"input": inputs, "family": "ordinary", "group": str(i)})
        if self.malformed:
            rows[-1] = "private-malformed-row"
        return {"examples": rows}


async def generated(spec, provider, reports, *, policy=POLICY, total=4):
    plan = build(spec, spec, resolver)

    async def report(value):
        reports.append(value)

    return await generate_native(
        spec,
        total,
        provider,
        report,
        run_id="admission",
        resolve_model=lambda: "generator",
        classify_failure=lambda error: "fatal",
        request_bytes=lambda p: len(json.dumps(p)),
        version="dataset-v6",
        generation_plan=plan,
        task_proof_policy="best-effort-v1",
        input_admission_policy=policy,
        concurrency=1,
    )


def test_generated_valid_siblings_survive_and_replenish_without_executing_invalid_rows(
    function_spec,
):
    spec = checked_spec(function_spec)
    provider, reports = Generated(spec, malformed=True), []
    rows = asyncio.run(generated(spec, provider, reports))
    assert rows and len(rows) <= 4
    assert all(not inspect_input(spec, row["input"], policy=POLICY) for row in rows)
    counters = next(
        value["input_rejections"] for value in reversed(reports) if "input_rejections" in value
    )
    assert counters["geometry:invalid_span_review_coordinates"] > 0
    assert counters["$row:invalid_generated_row"] > 0
    assert max(value.get("generated_attempts", 0) for value in reports) <= 8
    assert all(":generate:" in call or ":audit:" in call for call in provider.calls)


def test_persistent_bad_geometry_stops_at_existing_bound_without_audit_or_workflow(
    function_spec,
):
    spec = checked_spec(function_spec)
    provider, reports = Generated(spec, all_invalid=True), []
    with pytest.raises(ValueError, match="insufficient_evidence"):
        asyncio.run(generated(spec, provider, reports))
    assert all(":generate:" in call for call in provider.calls)
    assert max(value.get("generated_attempts", 0) for value in reports) == 8
    assert reports[-1]["task_proof"]["retained_rows"] == 0


def test_generation_keeps_implicit_example_type_contract_without_a_schema(function_spec):
    class WrongType:
        async def call(self, model, payload, *, operation):
            assert ":generate:" in operation
            count = json.loads(payload["messages"][1]["content"])["count"]
            return {
                "examples": [
                    {"input": {"text": 7}, "group": str(i), "family": "ordinary"}
                    for i in range(count)
                ]
            }

    source = function_spec.model_copy(update={"input_schema": None})
    reports = []
    with pytest.raises(ValueError, match="insufficient_evidence"):
        asyncio.run(generated(source, WrongType(), reports))
    assert max(value.get("input_schema_rejections", 0) for value in reports) == 8


def test_new_marker_is_omitted_for_historical_identity_and_unknown_refused(
    function_spec,
):
    value = request(function_spec)
    raw = value.model_dump(mode="json")
    assert raw["semantics"].pop("input_admission_policy") == POLICY
    historical = CompileRequest.model_validate(raw)
    assert historical.semantics.input_admission_policy is None
    assert canonical(historical.model_dump(mode="json")) == canonical(raw)
    with pytest.raises(ValueError, match="input_admission_policy_unsupported"):
        validate_policy("future")
    with pytest.raises(ValueError, match="input_admission_policy_unsupported"):
        optimizer_contract({"budgets": {"input_admission_policy": "future"}})


def test_valid_provided_checked_inputs_prepare_and_resume_without_any_provider_calls(
    tmp_path, function_spec
):
    spec = checked_spec(function_spec)
    # The supplied path retains its existing 160/40/80 partition sizes.
    rows = [
        {"input": {**spec.inputs, "text": f"Alice provided {i}"}, "group": f"g{i}"}
        for i in range(280)
    ]
    value = request(spec, dataset={"inputs": rows})
    config = configuration()
    provider = LocalProvider(list(config.models), config.network)

    async def scenario():
        identity = digest(value.model_dump(mode="json"))
        for _ in range(2):
            async with LocalRunStore(
                tmp_path / "run", identity=identity, limits=value.limits
            ) as store:
                prepared = await prepare(value, LocalTransport(provider, store), store)
                assert [
                    len(prepared.train),
                    len(prepared.development),
                    len(prepared.final),
                ] == [160, 40, 80]
                assert (await store.usage()).calls == 0

    asyncio.run(scenario())


def test_generated_rejection_counts_survive_prepared_checkpoint_and_resume(
    tmp_path, function_spec, monkeypatch
):
    from seldon_compiler.generation import FAMILIES

    spec, generated_calls = checked_spec(function_spec), []
    value = request(spec)

    async def generate(spec, total, transport, report, **kwargs):
        generated_calls.append(kwargs)
        assert kwargs["input_admission_policy"] == POLICY
        await report(
            {
                "generated_attempts": total + 2,
                "input_rejections": {"geometry:invalid_span_review_coordinates": 2},
            }
        )
        return [
            {
                "input": {**spec.inputs, "text": f"Alice checkpoint {i}"},
                "group": f"g{i}",
                "family": FAMILIES[i % len(FAMILIES)],
            }
            for i in range(total)
        ]

    monkeypatch.setattr("seldon_compiler.preparation.generate_native", generate)
    config = configuration()
    provider = LocalProvider(
        [
            model.model_copy(update={"context_length": 131072, "max_output_tokens": 8192})
            for model in config.models
        ],
        config.network,
    )

    async def scenario():
        for _attempt in range(2):
            events = []

            async def event(value, events=events):
                events.append(value)

            identity = digest(value.model_dump(mode="json"))
            async with LocalRunStore(
                tmp_path / "generated-checkpoint", identity=identity, limits=value.limits
            ) as store:
                prepared = await prepare(
                    value, LocalTransport(provider, store), store, on_event=event
                )
                saved = await store.checkpoint("prepared_dataset:v1:" + identity)
                assert saved["input_rejections"] == {"geometry:invalid_span_review_coordinates": 2}
                expected = summarize(
                    source="generated",
                    generated_attempts=282,
                    supplied_rows=0,
                    retained_rows=280,
                    rejections={"geometry:invalid_span_review_coordinates": 2},
                )
                assert saved["input_admission"] == prepared.input_admission == expected
                assert events[-1] == {"input_admission": expected}
                assert events[0]["input_rejections"] == saved["input_rejections"]
                assert len(generated_calls) == 1
                assert (await store.usage()).calls == 0

    asyncio.run(scenario())


def test_comparison_report_and_export_sidecar_preserve_admission_summary_without_runtime_schema_change(  # noqa: E501
    tmp_path, function_spec
):
    from test_artifact_export import result_for
    from test_report_finalization import observed

    from seldon_compiler.artifact_export import export_artifact
    from seldon_compiler.report_finalization import (
        ReportOptions,
        build_alternative_reports,
    )
    from seldon_compiler.search import candidates

    admission = summarize(
        source="generated",
        generated_attempts=82,
        supplied_rows=0,
        retained_rows=75,
        rejections={"geometry:invalid_span_review_coordinates": 7},
    )
    _, plan = candidates(function_spec, ["custom-small"])
    observations = observed([{"input": {"text": "a"}}])
    reports = build_alternative_reports(
        function_spec,
        [plan],
        {plan.digest: observations},
        observations,
        options=ReportOptions(identity="admission", input_admission=admission),
        pins={"reference": "r", "custom-small": "c"},
        quality_reliable=True,
        provenance="held_out",
    )
    assert reports.alternatives[0]["report"]["input_admission"] == admission
    assert reports.alternatives[0]["report"]["candidate"]["samples"] == 1
    value = request(function_spec)
    result = result_for(value)
    candidate = result.alternatives[0]
    result = result.model_copy(
        update={
            "alternatives": (
                candidate.model_copy(
                    update={"evidence": {**candidate.evidence, "input_admission": admission}}
                ),
            )
        }
    )
    artifact = export_artifact(
        value, result, configuration(), candidate_id="measured-1", output=tmp_path / "export"
    )
    sidecar = json.loads((tmp_path / "export/evidence.json").read_text())
    assert sidecar == {
        "version": "compiler-input-evidence-v1",
        "candidate_id": "measured-1",
        "input_admission": admission,
    }
    assert artifact.manifest.runtime_version == "0.1.1.dev4"
    assert "input_admission" not in artifact.manifest.evidence.model_dump()
    assert all(
        isinstance(count, int) for count in sidecar["input_admission"]["rejections"].values()
    )


@pytest.mark.parametrize(
    "change",
    [
        {"retained_rows": 83},
        {"source": "supplied"},
        {"supplied_rows": 1},
    ],
)
def test_admission_summary_rejects_inconsistent_source_or_count_writers(change):
    with pytest.raises(ValueError, match="input_admission_summary_invalid"):
        summarize(
            **{
                "source": "generated",
                "generated_attempts": 82,
                "supplied_rows": 0,
                "retained_rows": 75,
                "rejections": {},
                **change,
            }
        )


def test_installed_cli_rejects_supplied_rows_before_creating_run(tmp_path, function_spec):
    spec = checked_spec(function_spec)
    value = request(
        spec, dataset={"inputs": [{"input": {**spec.inputs, "total": "0"}, "group": "one"}]}
    )
    requested, models = tmp_path / "request.json", tmp_path / "models.json"
    requested.write_text(value.model_dump_json())
    models.write_text(configuration().model_dump_json())
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "seldon_compiler.cli",
            "compile",
            "--request",
            str(requested),
            "--config",
            str(models),
            "--run-dir",
            str(tmp_path / "run"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert json.loads(result.stdout)["detail"]["check_id"] == "sum"
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("checked,minimum", [(False, "0.1.1.dev4"), (True, "0.1.1.dev5")])
def test_export_keeps_checks_and_declares_minimum_reader_and_invalid_replay_has_no_calls(
    tmp_path, function_spec, checked, minimum
):
    from seldon_runtime.artifact import ArtifactError, RuntimeBinding
    from test_artifact_export import result_for

    from seldon_compiler.artifact_export import export_artifact

    spec = checked_spec(function_spec) if checked else function_spec
    value, config = request(spec), configuration()
    artifact = export_artifact(
        value,
        result_for(value),
        config,
        candidate_id="measured-1",
        output=tmp_path / "artifact",
        include_examples=True,
    )
    assert artifact.manifest.runtime_version == minimum
    assert (artifact.manifest.spec.input_checks is not None) == checked
    calls = []

    async def provider(payload):
        calls.append(payload)
        return {"category": "support"}

    bindings = {
        key: RuntimeBinding(requirements=required, invoke=provider)
        for key, required in artifact.manifest.models.items()
    }
    if checked:
        with pytest.raises(ArtifactError):
            asyncio.run(artifact.run({**spec.inputs, "total": "0"}, bindings=bindings))
        assert calls == []
    assert asyncio.run(artifact.run(spec.inputs, bindings=bindings)).output == {
        "category": "support"
    }
    assert len(calls) == 1


def test_generation_real_http_and_sqlite_replay_keep_rejections_and_never_dispatch_bad_workflows(
    tmp_path, function_spec
):
    from aiohttp import web
    from provider_cases import model, policy, response, server
    from seldon_runtime.contracts import reference_plan
    from seldon_runtime.executor import execute

    spec, network_calls = checked_spec(function_spec), []

    async def scenario():
        async def handler(http_request):
            payload = await http_request.json()
            network_calls.append(payload)
            if payload["response_format"]["type"] == "json_object":
                body = json.loads(payload["messages"][1]["content"])
                examples = []
                for i in range(body["count"]):
                    inputs = copy.deepcopy(spec.inputs)
                    inputs["text"] = f"Alice HTTP {body['batch']}-{i}"
                    if i == 0:
                        inputs["spans"][0]["end"] = 999
                    examples.append({"input": inputs, "group": str(i), "family": "ordinary"})
                output = {"examples": examples}
            else:
                output = {"duplicate_groups": []}
            return web.json_response(response(output))

        async with server(handler) as endpoint:
            target = model(endpoint).model_copy(
                update={"context_length": 131072, "max_output_tokens": 8192}
            )
            provider = LocalProvider([target], policy(endpoint, allow_loopback_http=True))
            limits = request(spec).limits
            saved = None
            for attempt in range(2):
                async with LocalRunStore(
                    tmp_path / "HTTP-replay", identity="c" * 64, limits=limits
                ) as state:
                    transport = LocalTransport(provider, state)

                    class Adapter:
                        def __init__(self, owned_transport):
                            self.transport = owned_transport

                        async def call(self, model, payload, *, operation):
                            receipt = await self.transport.invoke(
                                target.id, payload, role="input_generation", operation_id=operation
                            )
                            assert receipt.response.error is None
                            return receipt.response.output

                    reports = []
                    rows = await generated(spec, Adapter(transport), reports)
                    counters = next(
                        value["input_rejections"]
                        for value in reversed(reports)
                        if "input_rejections" in value
                    )
                    assert counters["geometry:invalid_span_review_coordinates"] > 0
                    usage = await state.usage()
                    snapshot = (
                        copy.deepcopy(rows),
                        copy.deepcopy(reports),
                        len(network_calls),
                        usage.calls,
                    )
                    if attempt:
                        assert snapshot == saved
                    saved = snapshot
                    executed = []

                    async def workflow(model, payload, executed=executed):
                        executed.append(payload)
                        return {"category": "support"}

                    for row in rows:
                        await execute(
                            reference_plan(spec),
                            spec,
                            row["input"],
                            workflow,
                            contract="optimizer-correctness-v8",
                        )
                    assert len(executed) == len(rows)
                    assert len(network_calls) == usage.calls

    asyncio.run(scenario())
