"""Native compiler transport through real HTTP and durable accounting boundaries."""

import asyncio
from decimal import Decimal

import pytest
from aiohttp import web
from provider_cases import native_model, native_payload, policy, server
from pydantic import ValidationError

from seldon_compiler.local_models import ModelPrices, SecretReference
from seldon_compiler.local_provider import (
    LocalProvider,
    ProviderCallError,
    prepare_invocation,
)
from seldon_compiler.local_state import LocalRunStore, LocalStateError, RunLimits
from seldon_compiler.local_transport import LocalTransport


@pytest.mark.parametrize("protocol", ["system_one", "fastino_gliner"])
def test_native_real_http_normalizes_shared_wire_and_auth(monkeypatch, protocol):
    monkeypatch.setenv("NATIVE_KEY", "native-secret")
    seen = []
    kind = "choice" if protocol == "system_one" else "extract"
    expected = (
        {"release": "retain"}
        if kind == "choice"
        else [{"text": "Ada", "start": 0, "end": 3, "label": "PERSON"}]
    )

    async def handler(request):
        seen.append((dict(request.headers), await request.json()))
        result = (
            {"answers": {"release": {"choice": "retain"}}}
            if kind == "choice"
            else {"result": {"entities": {"PERSON": [{"text": "Ada", "start": 0, "end": 3}]}}}
        )
        return web.json_response(result | {"usage": {"input_tokens": 9, "output_tokens": 4}})

    async def scenario():
        async with server(handler) as endpoint:
            config = native_model(
                endpoint,
                protocol=protocol,
                auth_header="X-API-Key",
                credential=SecretReference(env="NATIVE_KEY"),
            )
            wire, original, bound = prepare_invocation(config, native_payload(kind))
            assert "primitive" not in wire and "max_tokens" not in wire
            assert original["primitive"]["kind"] == kind and bound == 64
            response = await LocalProvider(
                [config], policy(endpoint, allow_loopback_http=True)
            ).invoke(
                "native",
                native_payload(kind),
                role="candidate",
                operation_id="native:0",
            )
            if kind == "choice":
                assert response.output == expected
            else:
                assert [
                    {k: span[k] for k in ("text", "start", "end", "label")}
                    for span in response.output
                ] == expected
                assert response.output[0]["id"] and response.output[0]["document_id"]
            assert (response.input_tokens, response.output_tokens) == (9, 4)
            assert seen[0][0]["X-API-Key"] == "native-secret"
            assert "Authorization" not in seen[0][0]
            assert seen[0][1] == wire
            if kind == "choice":
                assert wire["state"]["messages"] == original["messages"]
            else:
                assert wire["messages"] == [{"role": "user", "content": "Ada works here"}]
                assert wire["schema"]["entities"][0]["name"] == "PERSON"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "changes",
    [
        {"revision": None},
        {"capabilities": ("chat",)},
        {"native_modes": ()},
        {"native_modes": ("spans",)},
        {"native_answers": ()},
        {"native_profile": {"host": {"envelope": "untrusted"}}},
    ],
)
def test_native_config_requires_explicit_consistent_capabilities(changes):
    with pytest.raises(ValidationError):
        native_model("https://native.example/invoke", **changes)


@pytest.mark.parametrize(
    "change",
    ["wrong_kind", "unqualified_mode", "wrong_answer", "missing_bound", "extra_wire"],
)
def test_native_invalid_requests_fail_before_network(change):
    request = native_payload()
    config = native_model("https://native.example/invoke")
    if change == "wrong_kind":
        request = native_payload("extract")
    elif change == "unqualified_mode":
        request["primitive"]["config"]["mode"] = "unknown"
    elif change == "wrong_answer":
        request["primitive"]["config"]["questions"]["release"]["type"] = "unknown"
    elif change == "missing_bound":
        request.pop("max_tokens")
    else:
        request["endpoint"] = "https://other.invalid"
    with pytest.raises(ProviderCallError) as exc:
        prepare_invocation(config, request)
    assert exc.value.dispatched is False


@pytest.mark.parametrize("failure", ["identity", "invalid_choice", "secret", "malformed"])
def test_native_invalid_response_is_opaque_and_not_retried(monkeypatch, failure):
    monkeypatch.setenv("NATIVE_KEY", "native-secret")
    seen = []

    async def handler(request):
        seen.append(True)
        if failure == "malformed":
            return web.Response(text="native-secret {invalid")
        body = {
            "answers": {"release": {"choice": "retain"}},
            "usage": {"input_tokens": 9, "output_tokens": 4},
        }
        if failure == "identity":
            body["model"] = "wrong-deployment"
        elif failure == "invalid_choice":
            body["answers"]["release"]["choice"] = "unknown"
        else:
            body["debug"] = "native-secret"
        return web.json_response(body)

    async def scenario():
        async with server(handler) as endpoint:
            provider = LocalProvider(
                [native_model(endpoint, credential=SecretReference(env="NATIVE_KEY"))],
                policy(endpoint, allow_loopback_http=True),
            )
            if failure in {"identity", "invalid_choice"}:
                result = await provider.invoke(
                    "native",
                    native_payload(),
                    role="candidate",
                    operation_id="invalid:0",
                )
                assert result.output is None
                assert result.error == (
                    "model_identity_changed" if failure == "identity" else "invalid_provider_output"
                )
                assert (result.input_tokens, result.output_tokens) == (9, 4)
            else:
                with pytest.raises(ProviderCallError) as exc:
                    await provider.invoke(
                        "native",
                        native_payload(),
                        role="candidate",
                        operation_id="invalid:0",
                    )
                assert exc.value.dispatched is True
                assert exc.value.__context__ is None
                assert "native-secret" not in str(exc.value)

    asyncio.run(scenario())
    assert seen == [True]


@pytest.mark.parametrize("valid", [True, False])
def test_native_http_reserves_and_replays_without_changing_wire_contract(tmp_path, valid):
    calls = []

    async def scenario():
        async with LocalRunStore(
            tmp_path / "run",
            identity="a" * 64,
            limits=RunLimits(max_calls=4, max_output_tokens=256, max_seconds=60, max_concurrency=1),
        ) as db:

            async def handler(request):
                calls.append(await request.json())
                assert (await db.usage()).output_tokens == 64
                return web.json_response(
                    {
                        "answers": {"release": {"choice": "retain" if valid else "invalid"}},
                        "usage": {"input_tokens": 9, "output_tokens": 4},
                    }
                )

            async with server(handler) as endpoint:
                config = native_model(
                    endpoint,
                    prices=ModelPrices(
                        input_per_million=1,
                        output_per_million=2,
                        source="fixture",
                        observed_at="2026-12-04T00:00:00Z",
                    ),
                )
                transport = LocalTransport(
                    LocalProvider([config], policy(endpoint, allow_loopback_http=True)),
                    db,
                )
                first = await transport.invoke(
                    "native",
                    native_payload(),
                    role="candidate",
                    operation_id="native:0",
                )
                assert first.response.output == ({"release": "retain"} if valid else None)
                assert first.response.error == (None if valid else "invalid_provider_output")
                assert first.cost_usd == Decimal("0.000017")
                assert (
                    await transport.invoke(
                        "native",
                        native_payload(),
                        role="candidate",
                        operation_id="native:0",
                    )
                ).replayed
                changed = native_payload(max_tokens=65)
                with pytest.raises(LocalStateError, match="operation_identity_mismatch"):
                    await transport.invoke(
                        "native", changed, role="candidate", operation_id="native:0"
                    )
                assert (await db.usage()).calls == 1

    asyncio.run(scenario())
    assert len(calls) == 1 and "max_tokens" not in calls[0]


@pytest.mark.parametrize("state_form", ["messages", "json", "text"])
def test_system_one_profile_and_wrapped_unknown_usage(state_form):
    seen = []

    async def handler(request):
        seen.append(await request.json())
        return web.json_response(
            {"success": True, "result": {"answers": {"release": {"choice": "retain"}}}}
        )

    async def scenario():
        async with server(handler) as endpoint:
            config = native_model(
                endpoint,
                native_profile={"host": {"state_form": state_form, "envelope": "workers_ai"}},
            )
            provider = LocalProvider([config], policy(endpoint, allow_loopback_http=True))
            answer = await provider.invoke(
                "native", native_payload(), role="candidate", operation_id="wrapped:0"
            )
            assert answer.output == {"release": "retain"}
            assert answer.input_tokens is None and answer.output_tokens is None

    asyncio.run(scenario())
    assert ("text" in seen[0]["state"]) == (state_form == "text")


def test_gliner_context_measured_v3_uses_encoder_input_without_output_window():
    config = native_model(
        "https://native.example/invoke", protocol="fastino_gliner", context_length=128
    )
    wire, bounded, allowance = prepare_invocation(
        config,
        native_payload("extract", seldon_output_token_policy="context_measured_v3"),
    )
    assert wire["schema"]["entities"] and allowance == 64
    assert bounded["seldon_output_token_policy"] == "context_measured_v3"
    with pytest.raises(ProviderCallError, match="token_limit"):
        prepare_invocation(config, native_payload("extract"))


def test_legacy_chat_model_serialization_preserves_resume_identity():
    from seldon_compiler.contracts import digest
    from seldon_compiler.local_models import LocalModel

    legacy = {
        "id": "chat",
        "upstream_model": "old-deployment",
        "endpoint": "https://models.example/chat/completions",
        "protocol": "openai-chat-completions",
        "capabilities": ["chat"],
        "context_length": 8192,
        "max_output_tokens": 256,
        "revision": None,
        "credential": None,
        "prices": None,
    }
    current = LocalModel.model_validate(legacy)
    assert current.model_dump(mode="json") == legacy
    assert digest(current.model_dump(mode="json")) == digest(legacy)
    changed = LocalModel.model_validate(legacy | {"auth_header": "X-API-Key"})
    assert changed.model_dump(mode="json")["auth_header"] == "X-API-Key"
    assert digest(changed.model_dump(mode="json")) != digest(legacy)
