"""Real bounded dataset generation retains hosted requests and audit decisions."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from seldon_runtime.output_budget import _OUTPUT_FIELDS, MARKER, PROFILE_KEY

from seldon_compiler import generation
from seldon_compiler.contracts import canonical, digest

SPEC = SimpleNamespace(
    calls=[SimpleNamespace(model="openai/gpt-5.6-luna")],
    inputs={"text": "original input"},
    model_dump=lambda: {"inputs": {"text": "original input"}},
)


def request_bytes(payload):
    body = {k: v for k, v in payload.items() if k not in _OUTPUT_FIELDS | {MARKER, PROFILE_KEY}}
    return len(canonical(body).encode()) + 256 * len(payload["messages"])


class Provider:
    def __init__(self):
        self.requests = []

    async def call(self, model, payload, *, operation):
        self.requests.append([model, payload, operation])
        body = json.loads(payload["messages"][1]["content"])
        if ":generate:" in operation:
            return {
                "examples": [
                    {
                        "group": f"situation-{body['batch']}-{i}",
                        "family": generation.FAMILIES[i % 5],
                        "input": {"text": f"Independent situation {body['batch'] * 10 + i}"},
                    }
                    for i in range(body["count"])
                ]
            }
        if ":verify:" in operation:
            return {
                "verdicts": [
                    {"pair_id": p["pair_id"], "same_situation": p["pair_id"] % 2 == 0} for p in body
                ]
            }
        if ":candidates:" in operation:
            start, stop = body["new_start"], body["new_stop"]
            return {"duplicate_groups": [[0, max(1, start)]] if stop > max(1, start) else []}
        return {"duplicate_groups": []}


def run(provider, report, **options):
    return generation.generate_native(
        SPEC,
        20,
        provider,
        report,
        run_id="generation-extraction-golden",
        resolve_model=lambda: "customer-generator",
        classify_failure=lambda error: "fatal",
        request_bytes=request_bytes,
        **options,
    )


def test_complete_generation_and_audits_preserve_pre_extraction_vectors():
    cases = json.loads(
        (Path(__file__).parent / "fixtures" / "generation_phase_golden.json").read_text()
    )

    async def scenario():
        for case in cases:
            provider, reports = Provider(), []

            async def report(value, reports=reports):
                reports.append(json.loads(json.dumps(value)))

            options = dict(case["options"])
            model = options.pop("managed_generation_model", "openai/gpt-5.6-luna")
            rows = await generation.generate_native(
                SPEC,
                20,
                provider,
                report,
                run_id="generation-extraction-golden",
                resolve_model=lambda model=model: model,
                classify_failure=lambda error: "fatal",
                request_bytes=request_bytes,
                **options,
            )
            assert digest(provider.requests) == case["requests_digest"]
            assert digest(rows) == case["rows_digest"]
            assert digest(reports) == case["reports_digest"]
            assert [r[2] for r in provider.requests] == case["operations"]
            assert [r[0] for r in provider.requests] == case["model_ids"]
            assert len(rows) == case["row_count"]

    asyncio.run(scenario())


def test_malformed_batches_exhaust_the_original_bounded_generation_budget():
    class Malformed(Provider):
        async def call(self, model, payload, *, operation):
            self.requests.append([model, payload, operation])
            return {"examples": []}

    async def scenario():
        provider, reports = Malformed(), []

        async def report(value):
            reports.append(value)

        with pytest.raises(ValueError, match="^insufficient_evidence$"):
            await run(provider, report, version="dataset-v4")
        assert (
            sum(json.loads(r[1]["messages"][1]["content"])["count"] for r in provider.requests)
            == 40
        )
        assert len({r[2] for r in provider.requests}) == len(provider.requests)
        assert reports[-1]["generation_failures"] == len(provider.requests)

    asyncio.run(scenario())


def test_pending_audit_drains_both_submissions_and_is_not_reported_as_failed():
    class Pending(Exception):
        pass

    class Yielding(Provider):
        async def call(self, model, payload, *, operation):
            if ":audit:" in operation:
                self.requests.append([model, payload, operation])
                await asyncio.sleep(0)
                raise Pending()
            return await super().call(model, payload, operation=operation)

    async def scenario():
        provider, reports = Yielding(), []

        async def report(value):
            reports.append(value)

        with pytest.raises(Pending):
            await run(provider, report, version="dataset-v4", pending_exceptions=(Pending,))
        assert [r[2] for r in provider.requests if ":audit:" in r[2]] == [
            "dataset:v4:audit:0",
            "dataset:v4:audit:0:confirm",
        ]
        assert not any(
            summary["outcome"] == "failed"
            for value in reports
            for summary in value.get("dataset_audit", {}).values()
        )

    asyncio.run(scenario())


def test_empty_incremental_dataset_does_not_resolve_a_model_or_dispatch():
    def unused_model():
        raise AssertionError("zero rows must not require a generation model")

    async def scenario():
        provider = Provider()

        async def report(value):
            raise AssertionError("zero rows have no generation progress")

        assert (
            await generation.generate_native(
                SPEC,
                0,
                provider,
                report,
                run_id="empty",
                resolve_model=unused_model,
                classify_failure=lambda error: "fatal",
                request_bytes=request_bytes,
                version="dataset-v4",
            )
            == []
        )
        assert provider.requests == []

    asyncio.run(scenario())
