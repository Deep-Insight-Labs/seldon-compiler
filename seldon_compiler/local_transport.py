"""Durable local admission around customer HTTP calls.

This transport owns every local paid attempt. All methods are awaited; tests use
real SQLite and a local HTTP server at the provider boundary. Missing prices or
usage remain unknown, and an ambiguous dispatch cannot be automatically retried.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass
from decimal import Decimal

from .contracts import digest
from .local_provider import (
    LocalProvider,
    ProviderCallError,
    ProviderResponse,
    prepare_invocation,
)
from .local_state import LocalRunStore, LocalStateError


@dataclass(frozen=True)
class InvocationReceipt:
    response: ProviderResponse
    cost_usd: Decimal | None
    # Replayed elapsed time is historical evidence, never a fresh latency sample.
    replayed: bool
    cost_bound_usd: Decimal | None = None


async def _drain(task):
    """Wait for durable authority even during repeated cancellation."""
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
        except Exception:
            # The caller inspects or propagates the completed task's outcome.
            if not task.done():
                raise


async def _settle(awaitable):
    task = asyncio.create_task(awaitable)
    await _drain(task)
    return task.result()


class LocalTransport:
    def __init__(self, provider: LocalProvider, state: LocalRunStore):
        # Freeze configuration independently of mutable caller-owned dictionaries.
        self._provider = provider
        self._frozen = LocalProvider(list(provider.models.values()), provider.network)
        self._metadata_digest = self._provider_digest()
        self._state = state
        self.configuration_digest = digest(
            {
                "models": [
                    self._frozen.models[key].model_dump(mode="json", exclude={"credential"})
                    for key in sorted(self._frozen.models)
                ],
                "network": self._frozen.network.model_dump(mode="json"),
            }
        )

    def _provider_digest(self):
        return digest(
            {
                "models": [
                    self._provider.models[key].model_dump(mode="json")
                    for key in sorted(self._provider.models)
                ],
                "network": self._provider.network.model_dump(mode="json"),
            }
        )

    def _verify_configuration(self):
        if self._provider_digest() != self._metadata_digest:
            raise ProviderCallError("provider_configuration_changed", dispatched=False)

    @property
    def models(self):
        return {key: value.model_copy(deep=True) for key, value in self._frozen.models.items()}

    async def invoke(
        self,
        model_id: str,
        payload: dict,
        *,
        role: str,
        operation_id: str,
        pool: str | None = None,
    ) -> InvocationReceipt:
        self._verify_configuration()
        model = self._frozen.models.get(model_id)
        if model is None:
            raise ProviderCallError("model_not_configured", dispatched=False)
        wire, invocation, output_limit = prepare_invocation(model, payload)
        prices = model.prices
        bound = (
            (
                Decimal(model.context_length) * prices.input_per_million
                + Decimal(output_limit) * prices.output_per_million
            )
            / Decimal(1_000_000)
            if prices is not None
            else None
        )
        identity = digest(
            {
                "wire": wire,
                "model": model.model_dump(mode="json", exclude={"credential"}),
                "network": self._frozen.network.model_dump(mode="json"),
                **({"native_invocation": invocation} if "primitive" in invocation else {}),
            }
        )
        attempt = await self._state.reserve(
            operation_id,
            role=role,
            model=model_id,
            request_digest=identity,
            max_output_tokens=output_limit,
            cost_bound_usd=bound,
            pool=pool,
        )
        if attempt.state == "completed":
            saved = attempt.output
            return InvocationReceipt(
                ProviderResponse(**saved["response"]),
                Decimal(saved["cost_usd"]) if saved["cost_usd"] is not None else None,
                replayed=True,
                cost_bound_usd=bound,
            )
        remaining = (await self._state.available(pool)).seconds
        deadline = asyncio.get_running_loop().time() + remaining
        claim = asyncio.create_task(self._state.mark_sent(operation_id))
        try:
            async with asyncio.timeout_at(deadline):
                await asyncio.shield(claim)
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError
        except (asyncio.CancelledError, TimeoutError):
            # Preserve the actual claim result. A cancelled losing claimant must
            # never release a concurrent owner's already-dispatched reservation.
            await _drain(claim)
            if not claim.cancelled() and claim.exception() is None:
                await _settle(self._state.not_sent(operation_id))
            raise
        context = {
            "entity_id": self._state.identity,
            "correlation_id": operation_id,
            "role": role,
            "model_id": model_id,
        }
        logger = logging.getLogger(__name__)
        logger.info(
            "local_provider_started",
            extra=context | {"operation": "local_provider_started"},
        )
        try:
            async with asyncio.timeout_at(deadline):
                self._verify_configuration()
                response = await self._provider.invoke(
                    model_id,
                    invocation,
                    role=role,
                    operation_id=operation_id,
                )
        except ProviderCallError as exc:
            policy = self._frozen.network.received_error_policy
            if policy == "fail_row" and exc.dispatched and exc.upstream_status is not None:
                # A received error response: the outcome is known, the charge is
                # not. Complete it as a failed receipt held at its full bound so it
                # is never resent and its row fails, instead of stopping the run.
                logger.warning(
                    "local_provider_failed",
                    extra=context | {"operation": "local_provider_failed", "error_type": exc.code},
                )
                response = ProviderResponse(None, None, None, 0.0, error=exc.code)
                await self._state.complete(
                    operation_id,
                    output={"response": asdict(response), "cost_usd": None},
                    output_tokens=None,
                    cost_usd=None,
                )
                return InvocationReceipt(response, None, replayed=False, cost_bound_usd=bound)
            settle = self._state.not_sent if exc.dispatched is False else self._state.mark_uncertain
            await _settle(settle(operation_id))
            logger.warning(
                "local_provider_failed",
                extra=context | {"operation": "local_provider_failed", "error_type": exc.code},
            )
            raise
        except BaseException as exc:
            await _settle(self._state.mark_uncertain(operation_id))
            logger.warning(
                "local_provider_interrupted",
                extra=context
                | {
                    "operation": "local_provider_interrupted",
                    "error_type": type(exc).__name__,
                },
            )
            raise
        cost = (
            (
                Decimal(response.input_tokens) * prices.input_per_million
                + Decimal(response.output_tokens) * prices.output_per_million
            )
            / Decimal(1_000_000)
            if prices is not None
            and response.input_tokens is not None
            and response.output_tokens is not None
            else None
        )
        try:
            await self._state.complete(
                operation_id,
                output={
                    "response": asdict(response),
                    "cost_usd": str(cost) if cost is not None else None,
                },
                output_tokens=response.output_tokens,
                cost_usd=cost,
                allow_overrun=self._frozen.network.usage_overrun_policy == "record",
            )
        except BaseException:
            # A failed receipt write is not a free or completed request. The store
            # preserves a committed receipt if cancellation raced its commit.
            try:
                await _settle(self._state.mark_uncertain(operation_id))
            except LocalStateError as exc:
                logger.error(
                    "local_receipt_recovery_failed",
                    extra=context
                    | {
                        "operation": "local_receipt_recovery_failed",
                        "error_type": exc.code,
                    },
                )
            raise
        logger.info(
            "local_provider_completed",
            extra=context
            | {
                "operation": "local_provider_completed",
                "duration_ms": response.elapsed_ms,
            },
        )
        return InvocationReceipt(response, cost, replayed=False, cost_bound_usd=bound)
