"""dataset-v7: scenario-guided generation, exact deduplication and soft sizes."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from seldon_runtime.output_budget import resolve

from seldon_compiler import simple_dataset as simple
from seldon_compiler.generation import generate_native, split_native
from seldon_compiler.generation_planning import (
    FAMILIES,
    SCENARIO_CHARS,
    SCENARIO_HISTORY,
    ReceivedProviderError,
    build,
    received_disposition,
    request,
    validate,
)


def resolver(payload):
    return resolve(
        payload,
        SimpleNamespace(context_length=131072, max_output_tokens=8192),
        "bounded_8192",
        body=lambda value, target: value,
        estimator_for=lambda target: None,
    )


def plan_for(spec, version=simple.PLAN_VERSION):
    return build(spec, spec, resolver, version=version)


class Provider:
    """Answers each batch with distinct inputs unless a test overrides ``answer``."""

    def __init__(self, answer=None):
        self.calls = []
        self.answer = answer

    async def call(self, model, payload, *, operation):
        self.calls.append((operation, payload))
        body = json.loads(payload["messages"][1]["content"])
        if self.answer is not None:
            return self.answer(body, len(self.calls) - 1)
        return {
            "examples": [
                {
                    "scenario": f"situation {body['batch']}-{i}",
                    "family": FAMILIES[(body["batch"] + i) % len(FAMILIES)],
                    "input": {"text": f"situation {body['batch']}-{i}"},
                }
                for i in range(body["count"])
            ]
        }


def batch_of(body, prefix="case", count=None):
    return [
        {
            "scenario": f"{prefix} {body['batch']}-{i}",
            "family": "ordinary",
            "input": {"text": f"{prefix} {body['batch']}-{i}"},
        }
        for i in range(body["count"] if count is None else count)
    ]


def run(spec, provider, total=40, **options):
    reports = []

    async def report(value):
        reports.append(value)

    rows = asyncio.run(
        generate_native(
            spec,
            total,
            provider,
            report,
            run_id="simple-dataset",
            resolve_model=lambda: "generator",
            classify_failure=received_disposition,
            request_bytes=lambda payload: len(json.dumps(payload)),
            version=simple.VERSION,
            generation_plan=options.pop("generation_plan", None) or plan_for(spec),
            **options,
        )
    )
    return rows, reports


def bodies(provider):
    return [json.loads(payload["messages"][1]["content"]) for _, payload in provider.calls]


def test_target_is_met_without_any_audit_call(function_spec):
    provider = Provider()
    rows, reports = run(function_spec, provider, total=40)
    assert len(rows) == 40
    assert all(":generate:" in operation for operation, _ in provider.calls)
    assert len({operation for operation, _ in provider.calls}) == len(provider.calls)
    assert set(rows[0]) == {"input", "family", "group", "critical"}
    assert len({row["group"] for row in rows}) == 40
    summary = reports[-1]["dataset_generation"]
    assert summary["stop_reason"] == "target_met"
    assert summary["target_met"] is True
    assert summary["generation_version"] == "dataset-v7"


def test_later_batches_see_earlier_scenarios_as_text(function_spec):
    provider = Provider()
    run(function_spec, provider, total=60)
    sent = bodies(provider)
    assert sent[0]["scenarios_so_far"] == []
    later = sent[-1]["scenarios_so_far"]
    assert "situation 0-0" in later
    assert "scenarios_so_far" in provider.calls[0][1]["messages"][0]["content"]


def test_v4_request_asks_for_every_field_hosted_preview_admission_requires(function_spec):
    # Hosted preview admission rejects rows without a nonempty string group
    # ($dataset:group_required). A live study rejected 20 of 20 preview rows when
    # the v4 request omitted it.
    import re

    system = request(plan_for(function_spec), count=2, batch="preview", seed=7)["messages"][0]
    shape = re.search(r"\{examples:\[\{([^}]*)\}\]\}", system["content"]).group(1)
    fields = {part.split(":")[0] for part in shape.split(",")}
    assert {"group", "family", "input", "scenario"} <= fields


def test_scenario_history_is_bounded(function_spec):
    plan = plan_for(function_spec)
    payload = request(
        plan,
        count=1,
        batch=0,
        seed=7,
        scenarios=[f"line {i} " + "x" * 500 for i in range(SCENARIO_HISTORY + 50)],
    )
    lines = json.loads(payload["messages"][1]["content"])["scenarios_so_far"]
    assert len(lines) == SCENARIO_HISTORY
    assert lines[0].startswith("line 50 ")
    assert all(len(line) <= SCENARIO_CHARS for line in lines)


def test_repeated_inputs_are_dropped_and_the_run_still_completes(function_spec):
    # The provider keeps answering with the same five inputs (normalized copies).
    def answer(body, _):
        return {
            "examples": [
                {
                    "scenario": "same",
                    "family": FAMILIES[i % 5],
                    "input": {
                        "text": f"Repeated  Case {i % 5}" if i % 2 else f"repeated case {i % 5}"
                    },
                }
                for i in range(body["count"])
            ]
        }

    provider = Provider(answer)
    rows, reports = run(function_spec, provider, total=40)
    assert len(rows) == 5
    assert reports[-1]["dataset_generation"]["stop_reason"] == "novelty_exhausted"
    train, development, _, _, final = split_native(
        rows, simple.STANDARD_SIZES, 7, version=simple.VERSION
    )
    assert (len(train), len(development), len(final)) == (2, 1, 2)


def test_malformed_and_invalid_rows_do_not_fail_the_batch(function_spec):
    def answer(body, index):
        if index == 0:
            return {"examples": "not a list"}
        if body["batch"] != 1:
            return {"examples": batch_of(body, "ok")}
        return {
            "examples": [
                {"scenario": "bad", "family": "ordinary", "input": {"wrong": "key"}},
                {"scenario": "bad family", "family": "unknown", "input": {"text": "x"}},
                *batch_of(body, "ok", body["count"] - 2),
            ]
        }

    rows, reports = run(function_spec, Provider(answer), total=20)
    assert len(rows) == 20
    final_progress = [r for r in reports if "generation_failures" in r][-1]
    assert final_progress["generation_failures"] == 1
    assert final_progress["input_rejections"]["$row:invalid_generated_row"] > 0


def test_refusals_are_replaced_and_all_refused_reports_refusal(function_spec):
    def answer(body, index):
        if index % 2 == 0:
            raise ReceivedProviderError("provider_refusal")
        return {"examples": batch_of(body)}

    rows, _ = run(function_spec, Provider(answer), total=20)
    assert len(rows) == 20

    def refuse(body, index):
        raise ReceivedProviderError("provider_refusal")

    with pytest.raises(ValueError, match="provider_refusal"):
        run(function_spec, Provider(refuse), total=20)


def test_fatal_failure_reports_siblings_then_raises(function_spec):
    def answer(body, index):
        if body["batch"] == 1:
            raise TimeoutError("sent timeout")
        return {"examples": batch_of(body)}

    reports = []
    with pytest.raises(TimeoutError):

        async def report(value):
            reports.append(value)

        asyncio.run(
            generate_native(
                function_spec,
                40,
                Provider(answer),
                report,
                run_id="simple-dataset",
                resolve_model=lambda: "generator",
                classify_failure=received_disposition,
                request_bytes=len,
                version=simple.VERSION,
                generation_plan=plan_for(function_spec),
            )
        )
    assert reports[-1]["examples"] == 30


def test_truncation_shrinks_later_batches(function_spec):
    def answer(body, index):
        if body["count"] > 2:
            raise ReceivedProviderError("provider_output_truncated")
        return {"examples": batch_of(body)}

    provider = Provider(answer)
    rows, _ = run(function_spec, provider, total=100)
    assert len(rows) == 100
    counts = [body["count"] for body in bodies(provider)]
    assert counts[:4] == [10] * 4 and 5 in counts and counts[-1] <= 2
    assert sum(counts) <= 200


def test_below_the_split_floor_fails_before_search(function_spec):
    def answer(body, index):
        return {"examples": [{"scenario": "one", "family": "ordinary", "input": {"text": "one"}}]}

    with pytest.raises(ValueError, match="insufficient_evidence"):
        run(function_spec, Provider(answer), total=20, minimum_total=3)


def test_task_proof_is_best_effort(function_spec):
    def answer(body, index):
        return {"examples": [{"scenario": "one", "family": "ordinary", "input": {"text": "one"}}]}

    rows, reports = run(
        function_spec, Provider(answer), total=16, task_proof_policy="best-effort-v1"
    )
    assert len(rows) == 1
    assert reports[-1]["task_proof"]["retained_rows"] == 1


def test_previous_plan_versions_are_refused_before_provider_io(function_spec):
    provider = Provider()
    with pytest.raises(ValueError, match="generation_plan_invalid"):
        run(
            function_spec,
            provider,
            generation_plan=plan_for(function_spec, "generation-plan-v3"),
        )
    assert provider.calls == []


def test_v4_plan_estimates_the_scenario_line(function_spec):
    v3, v4 = plan_for(function_spec, "generation-plan-v3"), plan_for(function_spec)
    validate(v4, function_spec)
    assert v4["estimated_output_tokens"] > v3["estimated_output_tokens"]


@pytest.mark.parametrize(
    ("available", "expected"),
    [
        (120, (60, 20, 0, 0, 40)),
        (500, (60, 20, 0, 0, 40)),
        (60, (30, 10, 0, 0, 20)),
        (7, (4, 1, 0, 0, 2)),
        (3, (1, 1, 0, 0, 1)),
    ],
)
def test_sizes_shrink_in_proportion(available, expected):
    assert simple.scaled_sizes(simple.STANDARD_SIZES, available) == expected
    assert sum(expected) == min(available, 120)


def test_fewer_rows_than_used_splits_is_refused():
    with pytest.raises(ValueError, match="insufficient_evidence"):
        simple.scaled_sizes(simple.STANDARD_SIZES, 2)


def test_split_is_deterministic_disjoint_and_mixes_families():
    rows = [
        {"input": {"text": f"row {i}"}, "family": FAMILIES[i % 5], "group": f"g{i}"}
        for i in range(100)
    ]
    first = simple.split(rows, simple.STANDARD_SIZES, 7)
    assert simple.split(rows, simple.STANDARD_SIZES, 7) == first
    assert [len(part) for part in first] == [50, 17, 0, 0, 33]
    texts = [row["input"]["text"] for part in first for row in part]
    assert len(texts) == len(set(texts)) == 100
    for part in (first[0], first[1], first[4]):
        assert {row["family"] for row in part} == set(FAMILIES)


def test_compact_tasks_use_the_smaller_target(function_spec):
    assert simple.target_sizes(function_spec) == simple.STANDARD_SIZES
    long = function_spec.model_copy(update={"inputs": {"text": "word " * 2000}})
    assert simple.target_sizes(long) == simple.COMPACT_SIZES
    nested = function_spec.model_copy(update={"inputs": {"text": {"title": "a", "body": "b"}}})
    assert simple.target_sizes(nested) == simple.COMPACT_SIZES


def test_sampling_contract_is_frozen_from_sizes():
    assert simple.sampling(simple.STANDARD_SIZES) == {
        "version": "simple-dataset-v1",
        "target_sizes": [60, 20, 0, 0, 40],
        "minimum_sizes": [1, 1, 0, 0, 1],
        "max_generated_rows": 240,
    }
