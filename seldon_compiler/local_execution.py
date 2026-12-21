"""Actual runtime executions backed by local attempts and immutable evidence."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import asdict, replace
from decimal import Decimal

from seldon_runtime.executor import Execution, execute, validate_inputs
from seldon_runtime.native_adapter import validate_native_config
from seldon_runtime.output_budget import MARKER, resolve
from seldon_runtime.program_validation import validate_program

from .assessment import ExecutionFailure, failure_details
from .contracts import FunctionSpec, digest
from .local_provider import ProviderCallError, prepare_invocation
from .local_state import LocalStateError

# Pre-dispatch refusals that describe the candidate, not the run or its budget.
CANDIDATE_REFUSALS = frozenset({"request_invalid", "token_limit"})
# The interpreter's whole-program deadline (hosted serving parity).
PROGRAM_DEADLINE_SECONDS = 55


class LocalAggregates:
    def __init__(self, state):
        self.state = state

    async def load(self, key):
        return await self.state.checkpoint(key)

    async def save(self, key, value):
        await self.state.checkpoint(key, value)


class LocalBatch:
    terminal_exceptions = (LocalStateError, ProviderCallError)

    def __init__(self, spec, transport, state, semantics, models, *, pool=None):
        self.spec = FunctionSpec.model_validate(spec.model_dump(mode="json"))
        self.transport, self.state, self.semantics, self.pool = (
            transport,
            state,
            semantics,
            pool,
        )
        self.models = {key: model.model_copy(deep=True) for key, model in models.items()}
        self._slots = asyncio.Semaphore(state.limits.max_concurrency)
        # At most max_concurrency programs run at once, so a program's deadline
        # measures its own execution, not time spent queued behind other rows.
        self._programs = asyncio.Semaphore(state.limits.max_concurrency)
        self._existing_only = {}
        self._identity = digest(
            {
                "spec": self.spec.model_dump(mode="json"),
                "semantics": semantics.model_dump(mode="json"),
                "provider": transport.configuration_digest,
                "pool": pool,
            }
        )

    async def ensure(self, plan, rows, phase, *, timing, existing_only, terminal_jobs):
        validate_program(plan, self.spec)
        for step in plan.steps:
            if step.op in {"choice", "extract"}:
                validate_native_config(self.models[step.model], step.op, step.config)
        for row in rows:
            validate_inputs(self.spec, row["input"], plan)
        self._existing_only[(plan.digest, phase)] = existing_only

    async def execute(self, plan, example, phase, capacity_stop, *, score, terminal_jobs):
        key = "execution:" + digest([self._identity, plan.digest, example, phase])
        cached = await self.state.checkpoint(key)
        if cached is not None:
            value = dict(cached["execution"])
            value["path"] = tuple(value["path"])
            return replace(Execution(**value), timing_available=False), cached["cost"]
        if capacity_stop.is_set() or self._existing_only.get((plan.digest, phase)):
            return None
        async with self._programs:
            return await self._execute_admitted(key, plan, example)

    async def _execute_admitted(self, key, plan, example):
        receipts, occurrences = [], Counter()
        remaining = (await self.state.available(self.pool)).seconds
        if remaining <= 0:
            raise LocalStateError("protected_time_limit")
        start = time.monotonic()

        async def provider(model_id, payload):
            model = self.models.get(model_id)
            if model is None:
                raise ProviderCallError("model_not_configured", dispatched=False)
            if model.protocol != "openai-chat-completions":
                try:
                    _, bounded, _ = prepare_invocation(
                        model, {MARKER: self.spec.output_token_policy, **payload}
                    )
                except ProviderCallError as exc:
                    if exc.dispatched is not False or exc.code not in CANDIDATE_REFUSALS:
                        raise
                    # The native model cannot take this row (for example it exceeds
                    # the encoder window, the text is empty or the schema cannot be
                    # represented). Nothing was sent: fail this candidate row with
                    # fallback, as hosted serving does, instead of the run.
                    raise ValueError(exc.code) from None
            else:
                bounded, _, _ = resolve(
                    payload,
                    model,
                    self.spec.output_token_policy,
                    body=lambda value, _: value,
                    estimator_for=lambda _: None,
                )
            if "max_tokens" not in bounded:
                raise ProviderCallError("request_output_limit_required", dispatched=False)
            identity = digest([model_id, bounded])
            occurrence = occurrences[identity]
            occurrences[identity] += 1
            operation = "execute:" + digest([key, identity, occurrence])
            async with self._slots:
                receipt = await self.transport.invoke(
                    model_id,
                    bounded,
                    role="candidate",
                    operation_id=operation,
                    pool=self.pool,
                )
            receipts.append(receipt)
            if receipt.response.error:
                raise ValueError(receipt.response.error)
            return receipt.response.output

        def costs():
            known = sum((r.cost_usd for r in receipts if r.cost_usd is not None), Decimal(0))
            unknown = [r.cost_bound_usd for r in receipts if r.cost_usd is None]
            return known, unknown

        try:
            result = await execute(
                plan,
                self.spec,
                example["input"],
                provider,
                timeout=min(PROGRAM_DEADLINE_SECONDS, remaining),
                contract=self.semantics.optimizer_contract_version,
                conditional=self.semantics.conditional_workflows_enabled,
                instruction_envelope=self.semantics.instruction_envelope,
            )
        except self.terminal_exceptions:
            raise
        except (ValueError, TimeoutError) as exc:
            if (await self.state.usage()).unresolved_attempts:
                raise LocalStateError("unresolved_attempt") from None
            known, unknown = costs()
            details = failure_details(exc)
            raise ExecutionFailure(
                details["outcome"],
                details["code"],
                observed_ms=(time.monotonic() - start) * 1000,
                charge=float(known),
                accounting_complete=not unknown,
                charge_upper=(
                    float(sum(unknown, Decimal(0)))
                    if unknown and all(v is not None for v in unknown)
                    else None
                ),
            ) from None
        known, unknown = costs()
        cost = float(known) if not unknown else None
        result = replace(
            result,
            timing_available=result.timing_available and not any(r.replayed for r in receipts),
            attempt_accounting={
                "complete": not unknown,
                "known_usd": float(known),
                "unknown_upper_usd": (
                    float(sum(unknown, Decimal(0))) if all(v is not None for v in unknown) else None
                ),
            },
        )
        await self.state.checkpoint(key, {"execution": asdict(result), "cost": cost})
        return result, cost
