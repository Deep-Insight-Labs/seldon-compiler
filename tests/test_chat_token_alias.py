"""Explicit chat token aliases preserve logical budgets and durable request identity."""

import asyncio
from decimal import Decimal

import pytest
from aiohttp import web
from provider_cases import model, native_model, payload, response, server
from pydantic import ValidationError
from test_local_transport import invoke, provider, state

from seldon_compiler.contracts import canonical, digest
from seldon_compiler.local_provider import ProviderCallError, prepare_invocation
from seldon_compiler.local_transport import LocalTransport

ALIASES = {"max_tokens": "max_completion_tokens"}


@pytest.mark.parametrize(
    "aliases",
    [
        {"temperature": "top_p"},
        {"max_tokens": "max_output_tokens"},
        {"max_completion_tokens": "max_tokens"},
        {"max_tokens": "max_completion_tokens", "model": "deployment"},
    ],
)
def test_only_the_explicit_chat_token_alias_is_accepted(aliases):
    with pytest.raises(ValidationError):
        model("https://fixture.example/chat", param_aliases=aliases)


@pytest.mark.parametrize("protocol", ["fastino_gliner", "system_one"])
def test_native_models_reject_chat_aliases(protocol):
    with pytest.raises(ValidationError, match="chat_parameter_alias_required"):
        native_model("https://fixture.example/native", protocol=protocol, param_aliases=ALIASES)


def test_default_and_empty_alias_preserve_legacy_wire_and_configuration_identity():
    plain = model("https://fixture.example/chat")
    explicit = model("https://fixture.example/chat", param_aliases={})
    assert explicit.model_dump(mode="json") == plain.model_dump(mode="json")
    assert "param_aliases" not in explicit.model_dump(mode="json")
    expected = (
        '{"max_tokens":64,"messages":[{"content":"classify positive","role":"user"}],'
        '"model":"uncatalogued-deployment","temperature":0}'
    )
    for configured in (plain, explicit):
        wire, logical, output_limit = prepare_invocation(configured, payload())
        assert canonical(wire) == expected
        assert output_limit == logical["max_tokens"] == 64
        assert "max_completion_tokens" not in logical
    aliased = model("https://fixture.example/chat", param_aliases=ALIASES)
    assert aliased.model_dump(mode="json")["param_aliases"] == ALIASES
    assert digest(aliased.model_dump(mode="json")) != digest(plain.model_dump(mode="json"))
    wire, logical, output_limit = prepare_invocation(aliased, payload())
    assert wire["max_completion_tokens"] == logical["max_tokens"] == output_limit == 64
    assert "max_tokens" not in wire and "max_completion_tokens" not in logical


@pytest.mark.parametrize("extra", [{"max_completion_tokens": 64}, {"max_tokens": 257}])
def test_alias_does_not_bypass_the_logical_output_contract(extra):
    configured = model("https://fixture.example/chat", param_aliases=ALIASES)
    with pytest.raises(ProviderCallError) as caught:
        prepare_invocation(configured, payload(**extra))
    assert caught.value.dispatched is False


def test_actual_alias_wire_size_is_checked_before_dispatch():
    configured = model("https://fixture.example/chat")
    _, logical, output_limit = prepare_invocation(configured, payload())
    exact_context = len(canonical(logical).encode()) + 256 * len(logical["messages"]) + output_limit
    exact = configured.model_copy(update={"context_length": exact_context})
    assert prepare_invocation(exact, payload())[2] == 64
    with pytest.raises(ProviderCallError, match="token_limit") as caught:
        prepare_invocation(exact.model_copy(update={"param_aliases": ALIASES}), payload())
    assert caught.value.dispatched is False


@pytest.mark.parametrize("invalid_answer", [False, True])
def test_real_endpoint_rejects_legacy_field_and_alias_settles_then_replays(
    tmp_path, invalid_answer
):
    received = []

    async def handler(request):
        body = await request.json()
        received.append(body)
        if "max_tokens" in body:
            return web.Response(status=400, text="legacy token field unsupported")
        assert body["max_completion_tokens"] == 64
        raw = response()
        if invalid_answer:
            raw["choices"][0]["message"]["content"] = "not JSON"
        return web.json_response(raw)

    async def scenario():
        async with server(handler) as endpoint:
            legacy = provider(endpoint)
            with pytest.raises(ProviderCallError) as rejected:
                await legacy.invoke("custom", payload(), role="reference", operation_id="legacy")
            assert rejected.value.upstream_status == 400
            configured = provider(endpoint, param_aliases=ALIASES)
            async with state(tmp_path) as db:
                transport = LocalTransport(configured, db)
                first = await invoke(transport)
                assert first.response.error == (
                    "invalid_provider_output" if invalid_answer else None
                )
                assert first.cost_usd == Decimal("0.000017")
                assert (await db.usage()).output_tokens == 4
                before = await db.usage()
            async with state(tmp_path) as db:
                replay = await invoke(LocalTransport(configured, db))
                assert replay.replayed and replay.response == first.response
                after = await db.usage()
                assert after.calls == before.calls == 1
                assert after.known_cost_usd == before.known_cost_usd == Decimal("0.000017")
                assert after.unresolved_attempts == 0
        assert len(received) == 2

    asyncio.run(scenario())
