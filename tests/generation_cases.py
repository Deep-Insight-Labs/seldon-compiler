"""Portable bounded-generation exercise for installed wheel and sdist probes."""

import asyncio
import json

from seldon_runtime.output_budget import _OUTPUT_FIELDS, MARKER, PROFILE_KEY

from seldon_compiler.contracts import FunctionSpec, canonical
from seldon_compiler.generation import FAMILIES, generate_native, split_native


def request_bytes(payload):
    """Explicit LLM framing matches the historical audit admission contract."""
    body = {k: v for k, v in payload.items() if k not in _OUTPUT_FIELDS | {MARKER, PROFILE_KEY}}
    return len(canonical(body).encode()) + 256 * len(payload["messages"])


def generation_response(payload, operation):
    """Deterministic provider fixture; independent verification rejects one proposed pair."""
    body = json.loads(payload["messages"][1]["content"])
    if ":generate:" in operation:
        return {
            "examples": [
                {
                    "group": f"situation-{body['batch']}-{i}",
                    "family": FAMILIES[i % len(FAMILIES)],
                    "input": {"text": f"Independent situation {body['batch'] * 10 + i}"},
                }
                for i in range(body["count"])
            ]
        }
    if ":verify:" in operation:
        return {
            "verdicts": [
                {"pair_id": pair["pair_id"], "same_situation": pair["pair_id"] == 0}
                for pair in body
            ]
        }
    if ":candidates:" in operation:
        return {"duplicate_groups": [[0, 1], [2, 3]]}
    return {"duplicate_groups": []}


async def exercise_generation(spec: FunctionSpec) -> dict[str, int]:
    """Run real generation, audit verification and isolated splits with a valid spec."""
    assert isinstance(spec, FunctionSpec)
    results = {}
    for version in ("dataset-v4", "dataset-v5"):
        requests, reports = [], []
        active = peak = 0

        class Transport:
            async def call(self, model, payload, *, operation, requests=requests):
                nonlocal active, peak
                assert model == "explicit-customer-generator"
                requests.append((operation, payload))
                active += 1
                peak = max(peak, active)
                try:
                    await asyncio.sleep(0)
                    return generation_response(payload, operation)
                finally:
                    active -= 1

        async def report(value, reports=reports):
            reports.append(json.loads(json.dumps(value)))

        rows = await generate_native(
            spec,
            20,
            Transport(),
            report,
            run_id="installed-generation-probe",
            resolve_model=lambda: "explicit-customer-generator",
            classify_failure=lambda error: "fatal",
            request_bytes=request_bytes,
            version=version,
            concurrency=2,
            minimum_total=10 if version == "dataset-v5" else None,
            private_exclusions=True,
        )
        operations = [operation for operation, _ in requests]
        assert len(operations) == len(set(operations))
        assert len(rows) == len({canonical(row["input"]) for row in rows}) == 20
        assert set(row["family"] for row in rows) == set(FAMILIES)
        assert peak <= 2 and active == 0
        generation_requests = [
            payload for operation, payload in requests if ":generate:" in operation
        ]
        assert (
            sum(json.loads(p["messages"][1]["content"])["count"] for p in generation_requests) <= 40
        )
        for payload in generation_requests:
            supplied = json.loads(payload["messages"][1]["content"])
            assert supplied["spec"]["calls"][0]["id"] == spec.calls[0].id
            assert supplied["spec"]["bindings"] == spec.model_dump()["bindings"]
        if version == "dataset-v4":
            assert operations[-2:] == ["dataset:v4:audit:0", "dataset:v4:audit:0:confirm"]
        else:
            assert operations[-2:] == [
                "dataset:v5:audit:0:candidates:0",
                "dataset:v5:audit:0:verify:0",
            ]
            inputs = {row["input"]["text"] for row in rows}
            assert "Independent situation 1" not in inputs
            assert "Independent situation 3" in inputs
            assert reports[-1]["dataset_generation"]["stop_reason"] == "target_met"
            audit = next(
                value["dataset_audit"]["0"]
                for value in reversed(reports)
                if "dataset_audit" in value
            )
            assert audit["confirmed_pairs"] == 1 and audit["rejected_pairs"] == 1
        splits = split_native(rows, (10, 0, 0, 0, 10), "frozen-seed", version=version)
        assert [len(part) for part in splits] == [10, 0, 0, 0, 10]
        training = {canonical(row["input"]) for row in splits[0]}
        confirmation = {canonical(row["input"]) for row in splits[-1]}
        assert training.isdisjoint(confirmation)
        results[version] = len(rows)
    return results
