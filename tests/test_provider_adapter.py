"""Injected async adapters retain durable admission and cannot alter frozen metadata."""

import asyncio

import pytest
from provider_cases import model, payload, policy

from seldon_compiler.local_provider import (
    LocalProvider,
    ProviderCallError,
    ProviderResponse,
)
from seldon_compiler.local_state import LocalRunStore, RunLimits
from seldon_compiler.local_transport import LocalTransport


class Adapter(LocalProvider):
    def __init__(self, state):
        endpoint = "https://adapter.example.test/v1/chat/completions"
        super().__init__([model(endpoint)], policy(endpoint))
        self.calls = []
        self.state = state

    async def invoke(self, model_id, payload, *, role, operation_id):
        usage = await self.state.usage()
        assert usage.calls == 1
        self.calls.append((model_id, role, operation_id))
        return ProviderResponse({"label": "adapter"}, 2, 3, 10)


def test_injected_async_adapter_survives_transport_and_replay(tmp_path):
    async def scenario():
        async with LocalRunStore(
            tmp_path / "run",
            identity="a" * 64,
            limits=RunLimits(
                max_calls=2, max_output_tokens=128, max_seconds=30, max_concurrency=1
            ),
        ) as state:
            adapter = Adapter(state)
            transport = LocalTransport(adapter, state)
            first = await transport.invoke(
                "custom", payload(), role="candidate", operation_id="candidate:1"
            )
            assert first.response.output == {"label": "adapter"}
            replay = await transport.invoke(
                "custom", payload(), role="candidate", operation_id="candidate:1"
            )
            assert replay.replayed and replay.response == first.response
            assert adapter.calls == [("custom", "candidate", "candidate:1")]

    asyncio.run(scenario())


@pytest.mark.parametrize("changed", ["model", "network"])
def test_mutated_adapter_configuration_fails_before_admission(tmp_path, changed):
    async def scenario():
        async with LocalRunStore(
            tmp_path / "run",
            identity="a" * 64,
            limits=RunLimits(
                max_calls=2, max_output_tokens=128, max_seconds=30, max_concurrency=1
            ),
        ) as state:
            adapter = Adapter(state)
            transport = LocalTransport(adapter, state)
            if changed == "model":
                adapter.models["custom"] = model(
                    "https://changed.example.test/v1/chat/completions"
                )
            else:
                adapter.network = policy(
                    "https://changed.example.test/v1/chat/completions"
                )
            with pytest.raises(
                ProviderCallError, match="provider_configuration_changed"
            ):
                await transport.invoke(
                    "custom", payload(), role="candidate", operation_id="candidate:1"
                )
            assert (await state.usage()).calls == 0
            assert adapter.calls == []

    asyncio.run(scenario())
