"""Standalone production compilation composed from shared compiler phases.

Only local resource, provider and publication adapters live here. Native round
planning, program construction, measurement, refinement, feedback and final report
selection are the same implementations imported by the hosted worker.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from functools import partial

from seldon_runtime.attempt_bound import program_attempt_bound

from . import planning
from .assessment import LocalJudge, Scorer
from .compile_contract import (
    CompiledAlternative,
    CompileRequest,
    CompileResult,
    LocalConfiguration,
    validate_configuration,
)
from .contracts import FunctionSpec, Plan, canonical, digest
from .execution_assessment import assess_execution
from .local_execution import LocalAggregates, LocalBatch
from .local_provider import ProviderCallError
from .local_state import LocalStateError, ResourceReserve
from .local_transport import LocalTransport
from .measurement import MeasurementOptions, MeasurementState, measure_batch
from .native_search import promote_screen, search_rounds
from .report_finalization import (
    FinalizationOptions,
    ReportOptions,
    build_alternative_reports,
    finalize_reports,
    select_report_alternatives,
    standard_runtime_policy,
    standard_timing_profile,
)
from .round_execution import DispatchResult
from .search import archive_frontier, candidates, finalists
from .selection import SelectionContext

_BUDGET_STOPS = frozenset(
    {
        "call_limit",
        "output_token_limit",
        "cost_limit",
        "time_limit",
        "protected_time_limit",
    }
)


class _Calls:
    def __init__(self, transport, role):
        self.transport, self.role = transport, role

    async def call(self, model, payload, *, operation, protect_qualification=True):
        receipt = await self.transport.invoke(
            model,
            payload,
            role=self.role,
            operation_id=operation,
        )
        if receipt.response.error:
            raise ValueError(receipt.response.error)
        return receipt.response.output


class _Publication:
    def __init__(self, spec, state, models):
        self.spec, self.state = spec, state
        self.pins = {
            key: value.revision
            or digest(value.model_dump(mode="json", exclude={"credential", "endpoint"}))
            for key, value in models.items()
        }
        self._metadata = {}

    async def restore(self, plans):
        expected = {p.digest for p in plans}
        final = await self.state.checkpoint("final_evidence")
        if final is not None:
            evidence = final["evidence"]
            alternatives = evidence["alternatives"]
            if expected == {a["plan_digest"] for a in alternatives}:
                self._metadata = {
                    k: evidence[k] for k in ("outcomes", "recommendation") if k in evidence
                }
                return alternatives, "final_evidence"
        # Finalizer writes each publication's immutable ref only after storing
        # its full report. The last completed shortlist member is authoritative.
        keys = ["report_publication:final:" + p.digest for p in reversed(plans)]
        keys.append("local_publication:initial")
        for key in keys:
            marker = await self.state.checkpoint(key)
            if marker:
                saved = await self.state.checkpoint(marker["ref"])
                if saved and expected == {a["plan_digest"] for a in saved["alternatives"]}:
                    self._metadata = saved["metadata"]
                    return saved["alternatives"], marker["ref"]
        return None

    async def publish(self, plans, observations, reference, *, options, **kwargs):
        kwargs.pop("conformance", None)
        built = build_alternative_reports(
            self.spec,
            plans,
            observations,
            reference,
            options=options,
            pins=self.pins,
            **kwargs,
        )
        self._metadata = {
            "outcomes": built.outcomes,
            "recommendation": built.recommendation,
        }
        saved = {"alternatives": built.alternatives, "metadata": self._metadata}
        key = "local_report:" + digest(saved)
        await self.state.checkpoint(key, saved)
        provenance = kwargs.get("provenance")
        stage = "initial" if provenance == "search" else "confirmation"
        await self.state.checkpoint("local_publication:" + stage, {"ref": key})
        return built.alternatives, key

    def metadata(self):
        return self._metadata

    def conformance(self, final, selected, plans):
        return {}

    async def close(self, outcome, evidence=None):
        if evidence is not None:
            await self.state.checkpoint(
                "final_evidence", {"outcome": outcome, "evidence": evidence}
            )


@dataclass
class _Progress:
    stage: str = "preparation"
    spec: FunctionSpec | None = None
    measurements: list[dict] = field(default_factory=list)
    observations: dict = field(default_factory=dict)


async def compile(
    request: CompileRequest, *, provider, state_store, on_event=None
) -> CompileResult:
    """Await a compile, retaining a structured partial result on known budget cutoffs.

    Cancellation and ambiguous provider dispatch propagate after draining. Neither
    authorizes finalization or another dispatch. ``on_event`` is async and awaited.
    """
    progress = _Progress()
    try:
        return await _compile(
            request,
            provider=provider,
            state_store=state_store,
            on_event=on_event,
            progress=progress,
        )
    except LocalStateError as exc:
        if exc.code not in _BUDGET_STOPS:
            raise
        usage = await state_store.usage()
        if usage.unresolved_attempts:
            raise LocalStateError("unresolved_attempt") from None
        consumed = asdict(usage)
        for key in ("known_cost_usd", "accounted_cost_usd"):
            if consumed[key] is not None:
                consumed[key] = str(consumed[key])
        result = CompileResult(
            request_digest=digest(request.model_dump(mode="json")),
            spec=progress.spec,
            status="partial",
            stop_reason=exc.code,
            report={
                "stage": progress.stage,
                "stop_reason": exc.code,
                "usage": consumed,
                "measurements": progress.measurements,
                "observations": [
                    {"candidate_id": key, "phase": phase, "rows": rows}
                    for (key, phase), rows in sorted(progress.observations.items())
                ],
            },
        )
        from .run_files import assert_no_secrets

        assert_no_secrets(result.model_dump(mode="json"), provider.models.values())
        await state_store.checkpoint("compile_result", result.model_dump(mode="json"))
        if on_event is not None:
            await on_event({"stage": "completed", "status": "partial", "reason": exc.code})
        return result


async def _compile(request, *, provider, state_store, on_event, progress) -> CompileResult:
    request = CompileRequest.model_validate(request.model_dump(mode="json"))
    from .run_files import assert_no_secrets

    assert_no_secrets(request.model_dump(mode="json"), provider.models.values())
    configuration = LocalConfiguration(
        models=tuple(provider.models.values()), network=provider.network
    )
    models = validate_configuration(request, configuration)
    request_digest = digest(request.model_dump(mode="json"))
    contract = {
        "request": request_digest,
        "configuration": digest(
            {
                "models": [
                    m.model_dump(mode="json", exclude={"credential"})
                    for m in sorted(configuration.models, key=lambda model: model.id)
                ],
                "network": configuration.network.model_dump(mode="json"),
            }
        ),
    }
    existing = await state_store.checkpoint("compile_contract", contract)
    if existing != contract:
        raise LocalStateError("compile_contract_changed")
    completed = await state_store.checkpoint("compile_result")
    if completed is not None:
        return CompileResult.model_validate(completed)

    async def event(value):
        if value.get("stage"):
            progress.stage = value["stage"]
        if on_event is not None:
            await on_event(value)

    from .datasets import nested
    from .preparation import prepare

    transport = LocalTransport(provider, state_store)
    prepared = await prepare(request, transport, state_store, on_event=event)
    spec, reference, space = prepared.spec, prepared.reference, list(prepared.space)
    chat_candidates = [
        key for key in request.roles.candidates if "chat" in models[key].capabilities
    ]
    progress.spec = spec
    train, development, final = prepared.train, prepared.development, prepared.final
    semantics, policy = request.semantics, request.preferences
    task_mode = bool(semantics.task_metrics_enabled and spec.evaluation and spec.evaluation.metric)
    from .report_metrics import task_classes

    selection_context = SelectionContext(
        evaluation=spec.evaluation,
        classes=task_classes(spec),
        seed=str(request.seed),
        constraint_bounds=bool(semantics.constraint_bounds),
        selection_uncertainty=bool(semantics.selection_uncertainty),
        specialist_inclusion=True,
    )
    scorer = Scorer(
        spec,
        judge_model=request.roles.judge,
        judge=LocalJudge(transport),
        workload_fidelity=True,
        semantics=semantics.evaluation_semantics,
        calibration_concurrency=request.limits.max_concurrency,
    )
    runtime_policy = standard_runtime_policy(policy)
    timing_profile = standard_timing_profile() if runtime_policy else None
    if timing_profile is not None:
        timing_profile["concurrency"] = min(
            timing_profile["concurrency"], request.limits.max_concurrency
        )
    frozen_runtime = {
        "runtime_policy": runtime_policy,
        "timing_profile": timing_profile,
    }
    if await state_store.checkpoint("runtime_policy", frozen_runtime) != frozen_runtime:
        raise LocalStateError("runtime_policy_changed")
    measurements = MeasurementState()
    progress.observations = measurements.observations
    options = MeasurementOptions(
        task_mode=task_mode,
        semantics=semantics.evaluation_semantics,
        drain_terminal_errors=True,
    )
    batch = LocalBatch(spec, transport, state_store, semantics, models)
    final_batch = LocalBatch(spec, transport, state_store, semantics, models, pool="confirmation")
    timing_slots = asyncio.Semaphore(timing_profile["concurrency"] if timing_profile else 1)

    class TimingBatch:
        terminal_exceptions = final_batch.terminal_exceptions

        async def ensure(self, *args, **kwargs):
            return await final_batch.ensure(*args, **kwargs)

        async def execute(self, *args, **kwargs):
            async with timing_slots:
                return await final_batch.execute(*args, **kwargs)

    timing_batch = TimingBatch()
    aggregates = LocalAggregates(state_store)
    cutoff = None
    search_stop = None
    quality_reliable = True
    judge_controls = None
    history, observed = [], []
    conditional_records, conditional_diagnostics, conditional_provenance = {}, {}, {}
    reserve_exists = False
    training_forecast = {}
    remaining = (await state_store.available()).seconds
    end = time.monotonic() + remaining

    required_models = {call.model for call in spec.calls} | set(request.roles.candidates)
    required_models.update(
        value
        for role, value in request.roles.model_dump().items()
        if role != "candidates" and value is not None
    )
    cost_evidence_available = all(models[key].prices is not None for key in required_models)

    async def available(pool=None):
        value = await state_store.available(pool)
        return planning.Available(
            value.calls,
            str(value.cost_usd) if value.cost_usd is not None else None,
            value.seconds,
            monetary_required=request.limits.max_cost_usd is not None,
            output_tokens=value.output_tokens,
            cost_evidence_available=cost_evidence_available,
        )

    async def measure(plan, rows, phase, *, timing=False, final_phase=False):
        nonlocal cutoff
        executor = (
            timing_batch if timing and timing_profile else final_batch if final_phase else batch
        )
        scorer.judge = LocalJudge(transport, pool="confirmation" if final_phase else None)
        scorer.protect_qualification = not final_phase and reserve_exists
        measured = await measure_batch(
            plan,
            rows,
            phase,
            spec=spec,
            reference=reference,
            scorer=scorer,
            options=replace(options, parallel_timing=bool(timing and timing_profile)),
            state=measurements,
            execution=executor,
            aggregates=aggregates,
            selection_context=selection_context,
            timing=timing,
            run_id=request_digest,
            assess=partial(
                assess_execution,
                terminal_exceptions=(LocalStateError, ProviderCallError),
            ),
        )
        progress.measurements.append({"phase": phase, **asdict(measured)})
        return measured

    judged = bool(spec.evaluator == "rubric" or (spec.evaluation and spec.evaluation.criteria))
    model_money = {
        key: (
            Decimal(model.context_length) * model.prices.input_per_million
            + Decimal(model.max_output_tokens) * model.prices.output_per_million
        )
        / Decimal(1_000_000)
        for key, model in models.items()
        if model.prices is not None
    }

    def bound(plan, count, baseline):
        # Admission forecasts never replace receipt cost. Token bounds use the
        # configured model ceilings even before a new candidate has measurements.
        calls = program_attempt_bound(plan, spec)
        used = {s.model for s in plan.steps if s.model}
        if plan.fallback:
            used.update(c.model for c in spec.calls)
        output = calls * max((models[k].max_output_tokens for k in used), default=0)
        judge_tokens = (
            models[request.roles.judge].max_output_tokens if judged and request.roles.judge else 0
        )
        priced = planning.program_cost_bound(plan, spec, model_money)
        judge_money = model_money.get(request.roles.judge) if judged else Decimal(0)
        cost = (
            (priced + judge_money) * count
            if priced is not None and judge_money is not None
            else None
        )
        schedule = planning.scheduling_basis(baseline.cost, baseline.p95_ms, training_forecast)
        value = planning.candidate_bound(
            plan,
            spec,
            count,
            unit_cost=schedule["cost"],
            p95_ms=schedule["p95_ms"],
            inflight=request.limits.max_concurrency,
            judge_cost=max((x for x in scorer.costs if x is not None), default=0),
            judge_seconds=max(scorer.latencies, default=0),
            model_costs=model_money,
        )
        return replace(
            value,
            attempts=count * (calls + int(judged)),
            usd=str(cost) if cost is not None else None,
            output_tokens=count * (output + judge_tokens),
        )

    async def protect_confirmation(baseline):
        nonlocal reserve_exists
        saved = await state_store.checkpoint("confirmation_reserve")
        if saved is None:
            live = await available()
            # Same report policy as hosted: preserve a bounded half of remaining
            # resources for confirmation; a partial report remains useful.
            sample_count = len(final) + (
                timing_profile["passes"] * min(timing_profile["samples"], len(final))
                if timing_profile
                else 3 * min(30, len(final))
            )
            largest = max(
                (bound(p, sample_count, baseline) for p in space),
                key=lambda b: (b.attempts, b.output_tokens),
            )
            ref = bound(reference, sample_count, baseline)
            calls = min(live.attempts // 2, 3 * largest.attempts + ref.attempts)
            tokens = min(live.output_tokens // 2, 3 * largest.output_tokens + ref.output_tokens)
            money = None
            if live.money is not None:
                forecast = (
                    3 * largest.money + ref.money
                    if largest.money is not None and ref.money is not None
                    else live.money
                )
                money = min(live.money / 2, forecast)
            seconds = min(
                live.seconds / 2,
                3 * (largest.seconds or live.seconds) + (ref.seconds or live.seconds),
            )
            saved = await state_store.checkpoint(
                "confirmation_reserve",
                ResourceReserve(
                    calls=calls,
                    output_tokens=tokens,
                    cost_usd=money,
                    seconds=seconds,
                ).model_dump(mode="json"),
            )
        await state_store.protect("confirmation", ResourceReserve.model_validate(saved))
        reserve_exists = True

    progress.stage = "reference"
    reference_train = await measure(reference, train, "reference:train")
    training_forecast = {
        "basis": "observed_canaries",
        "measured_samples": reference_train.samples,
        "cost": reference_train.cost,
        "p95_ms": reference_train.p95_ms,
    }
    progress.stage = "stability"
    stability_rows = [
        e for e in train[: min(20, len(train))] if digest(e["input"]) in measurements.expected
    ]
    stability = (
        await measure(reference, stability_rows, "stability:train") if stability_rows else None
    )
    if (
        stability is None
        or stability.failures
        or (not task_mode and not scorer.independent and (stability.quality or 0) < 0.95)
    ):
        quality_reliable = scorer.independent
    progress.stage = "calibration"
    if task_mode:
        quality_reliable = True
    else:
        from .evaluation import mechanical_preflight

        checked = [
            (e["input"], measurements.expected[digest(e["input"])])
            for e in train
            if digest(e["input"]) in measurements.expected
        ][:20]
        try:
            if scorer.independent and mechanical_preflight(spec, checked)["untested_checks"]:
                quality_reliable = False
            if spec.evaluator == "rubric" or scorer.independent:
                await scorer.calibrate(
                    checked, reference_quality=reference_train.quality, quality_floor=0
                )
            if scorer.independent:
                from .judge_controls import control_pairs, run_controls

                pairs = control_pairs(spec, request.seed)
                if pairs:
                    judge_controls = await run_controls(scorer, pairs)
                    quality_reliable = quality_reliable and judge_controls["status"] != "unreliable"
        except (LocalStateError, ProviderCallError):
            raise
        except (ValueError, TimeoutError):
            quality_reliable = False
    progress.stage = "confirmation_reserve"
    await protect_confirmation(reference_train)
    scorer.protect_qualification = True

    async def proposal_event(value):
        await event(
            value.model_dump(mode="json") if hasattr(value, "model_dump") else asdict(value)
        )

    async def allow_repair():
        return (await available()).seconds > 60

    async def native():
        nonlocal search_stop, observed
        eligible = list(space)
        for fidelity, screen in enumerate(nested(train)):
            ref_screen = await measure(reference, screen, "reference:train")
            current = [ref_screen]

            class IO:
                async def checkpoint(self, key, value=None):
                    return await state_store.checkpoint(key, value)

                def cutoff(self):
                    return measurements.report_cutoff

                async def begin(self, round_id, screen=screen):
                    await event({"stage": "search", "round": round_id, "fidelity": len(screen)})

                async def available(self):
                    return await available(), {"live_jobs": 0}

                async def bounds(self, unmeasured, screen=screen, ref_screen=ref_screen):
                    return {p.digest: bound(p, len(screen), ref_screen) for p in unmeasured}

                async def planned(self, round_id, snapshot):
                    await event(
                        {
                            "stage": "search",
                            "round": round_id,
                            "scheduled": len(snapshot["chosen"]),
                        }
                    )

                async def stopped(self, round_id, reason, snapshot):
                    await event({"stage": "search", "round": round_id, "reason": reason})

                async def pending(self, round_id, reason):
                    raise LocalStateError("unresolved_attempt")

                async def authorize(self, planned, members):
                    return planning.authorize_dispatch(
                        [
                            planning.ResourceBound(**planned["snapshot"]["bounds"][p.digest])
                            for p in members
                        ],
                        await available(),
                    )

                async def ensure(self, members, *, existing_only, screen=screen):
                    for plan in members:
                        await batch.ensure(
                            plan,
                            screen,
                            "search:structural",
                            timing=False,
                            existing_only=existing_only,
                            terminal_jobs=None,
                        )
                    return DispatchResult(False)

                async def measure(self, plan, screen=screen):
                    return await measure(plan, screen, "search:structural")

                async def started(self, plan, mode, current):
                    await event(
                        {
                            "stage": "search",
                            "candidate": plan.digest,
                            "status": "started",
                        }
                    )

                async def completed(self, plan, result, mode, current):
                    await event(
                        {
                            "stage": "search",
                            "candidate": plan.digest,
                            "status": "measured",
                            "samples": result.samples,
                        }
                    )

                async def timed_out(self, plan):
                    await event({"stage": "search", "reason": "insufficient_time"})

                async def waiting(self, jobs):
                    raise LocalStateError("unresolved_attempt")

            io = IO()
            outcome = await search_rounds(
                fidelity,
                space=space,
                eligible=eligible,
                current=current,
                reference=ref_screen,
                policy=policy,
                versions={
                    "contract": semantics.optimizer_contract_version,
                    "scheduler": planning.SCHEDULER_VERSION,
                    "snapshot": planning.SNAPSHOT_VERSION,
                    "libraries": planning.library_versions(),
                },
                report_mode=True,
                quality_reliable=quality_reliable,
                seed=request.seed,
                durable=True,
                state=io,
                execution=io,
                observer=io,
                planning_io=io,
            )
            history.extend(current)
            observed = select_report_alternatives(
                history,
                ref_screen,
                space,
                quality_reliable=quality_reliable,
                limit=len(space),
            )
            eligible = promote_screen(
                eligible,
                current,
                reference,
                task_mode=task_mode,
                selection_v2=True,
                reporting=True,
                final_screen=len(screen) == len(train),
            )
            if outcome.reason not in {planning.SPACE_EXHAUSTED, "report_cutoff"}:
                search_stop = outcome.reason
                break

    try:
        if request.roles.construction and (await available()).seconds > 60:
            from .proposals import proposal_payload, propose_programs

            extra = await propose_programs(
                spec,
                chat_candidates,
                prepared.primitives,
                _Calls(transport, "construction"),
                proposal_event,
                allow_repair,
                model=request.roles.construction,
                contract=semantics.structural_proposal,
                payload=proposal_payload(
                    spec,
                    chat_candidates,
                    prepared.primitives,
                    guidance=semantics.structural_proposal,
                    registry_version=(semantics.feedback_admission or {}).get("registry"),
                ),
            )
            space = candidates(spec, chat_candidates, extra=[*space[1:], *extra])
        await native()
        if (
            policy.gepa
            and request.roles.reflection
            and quality_reliable
            and (await available()).seconds > 0
        ):
            from .refinement import refine

            await measure(reference, development, "reference:development")
            retained = [
                e
                for e in development
                if e.get("labeled") or digest(e["input"]) in measurements.expected
            ]
            parents = [
                m
                for m in archive_frontier(observed)
                if m.key != reference.digest and not m.failures
            ][:2]
            for parent_index, parent_measurement in enumerate(parents if retained else []):
                parent = next(p for p in space if p.digest == parent_measurement.key)

                async def reflect(value, proposal, parent_index=parent_index):
                    return await _Calls(transport, "reflection").call(
                        request.roles.reflection,
                        {
                            "messages": [
                                {
                                    "role": "system",
                                    "content": (
                                        "Improve additive instructions only. "
                                        "Preserve every original "
                                        "obligation, literal, binding, schema and rule. Return "
                                        "{components: {component_id: text}} "
                                        "for the editable components."
                                    ),
                                },
                                {"role": "user", "content": canonical(value)},
                            ],
                            "max_tokens": 2048,
                            "response_format": {"type": "json_object"},
                        },
                        operation=f"gepa:reflect:{parent_index}:{proposal}",
                    )

                async def execute_one(plan, row, phase):
                    return await batch.execute(
                        plan,
                        row,
                        phase,
                        asyncio.Event(),
                        score=True,
                        terminal_jobs=None,
                    )

                descendants = await refine(
                    parent,
                    spec,
                    train,
                    retained,
                    measurements.expected,
                    execute_one,
                    reflect,
                    score=scorer.score,
                    assessment=scorer.score_result if scorer.independent else None,
                    task_metrics=task_mode,
                    isolated=True,
                    policy=policy,
                    semantics=semantics.evaluation_semantics,
                    span_grounding=True,
                    effective_native_edits=True,
                    seed=request.seed,
                    terminal_exceptions=(LocalStateError, ProviderCallError),
                )
                for descendant in descendants:
                    if descendant.digest not in {p.digest for p in space}:
                        space.append(descendant)
                        result = await measure(descendant, train, "search:gepa")
                        history.append(result)
                        observed.append(result)
        # Comparable development evidence precedes parent selection and final ranking.
        training_reference = reference_train
        if task_mode and development:
            history, reference_train = await _development(
                spec,
                space,
                history,
                reference,
                reference_train,
                development,
                policy,
                selection_context,
                measure,
                bound,
                available,
                state_store,
                "feedback_development_batch:v1",
                conditional_provenance=conditional_provenance,
            )
        if request.roles.reflection and (task_mode or semantics.conditional_workflows_enabled):
            result, provenance, diagnostics = await _feedback(
                request,
                prepared,
                transport,
                state_store,
                models,
                space,
                history,
                reference_train,
                training_reference,
                measurements,
                measure,
                bound,
                available,
                selection_context,
                event,
            )
            history.extend(result.measurements)
            conditional_diagnostics.update(diagnostics)
            conditional_provenance.update(provenance)
            if result.reason != "feedback_complete":
                await event({"stage": "feedback", "reason": result.reason})
        if task_mode and development:
            history, reference_train = await _development(
                spec,
                space,
                history,
                reference,
                reference_train,
                development,
                policy,
                selection_context,
                measure,
                bound,
                available,
                state_store,
                "development_batch:v1",
                conditional_provenance=conditional_provenance,
            )
            if semantics.conditional_workflows_enabled:
                history, conditional_records = _qualify_conditionals(
                    spec,
                    space,
                    history,
                    reference_train,
                    measurements.observations,
                    policy,
                    request.seed,
                    selection_context,
                    conditional_provenance,
                )
    except LocalStateError as exc:
        if exc.code not in _BUDGET_STOPS:
            raise
        search_stop = exc.code
        await event({"stage": "search", "reason": exc.code})

    async def final_measure(plan, rows, phase, *, timing=False):
        nonlocal cutoff
        try:
            return await measure(plan, rows, phase, timing=timing, final_phase=True)
        except LocalStateError as exc:
            if exc.code not in _BUDGET_STOPS:
                raise
            cutoff = exc.code
            await event({"stage": "confirmation", "reason": exc.code})

    async def timing_executor(measure, arms, *, allowed):
        from .measurement import gather_measurements

        await gather_measurements(
            measure(plan, rows, phase, timing=True) for plan, rows, phase in arms if allowed()
        )

    await event({"stage": "confirmation"})
    result = await finalize_reports(
        spec,
        space,
        history,
        reference,
        reference_train,
        final,
        final_measure,
        measurements.observations,
        options=FinalizationOptions(
            report=ReportOptions(
                identity=request_digest,
                preferences=policy.model_dump(mode="json"),
                workload_fidelity=True,
                selection_v2=True,
                task_metrics=task_mode,
                semantics=semantics.evaluation_semantics,
                constraint_bounds=bool(semantics.constraint_bounds),
                selection_uncertainty=bool(semantics.selection_uncertainty),
                specialist_inclusion=True,
                task_proof=prepared.task_proof,
                input_admission=prepared.input_admission,
            ),
            initial_development=task_mode,
            runtime_policy=runtime_policy,
            timing_profile=timing_profile,
        ),
        publication=_Publication(spec, state_store, models),
        checkpoint=state_store.checkpoint,
        remaining=lambda: max(0, end - time.monotonic()),
        quality_reliable=quality_reliable,
        can_measure=lambda: cutoff is None,
        cutoff_reason=lambda: cutoff,
        selection_context=selection_context,
        reference_quality=stability.quality
        if stability and not spec.evaluation and spec.evaluator != "rubric"
        else None,
        conditional=conditional_records,
        conditional_diagnostics=conditional_diagnostics,
        judge_controls=judge_controls,
        timing_executor=timing_executor if timing_profile else None,
    )
    alternatives = tuple(
        CompiledAlternative(
            candidate_id=item["plan_digest"],
            plan=Plan.model_validate(item["program"]),
            eligible=item["deployment_eligible"],
            evidence={
                **item["report"],
                "samples": item["report"]["candidate"]["samples"],
            },
        )
        for item in result.alternatives
    )
    status = (
        "partial"
        if result.outcome not in {"completed", "no_executable_alternative"}
        else ("completed" if any(a.eligible for a in alternatives) else "no_alternative")
    )
    report = result.evidence or {
        "alternatives": result.alternatives,
        "outcome": result.outcome,
    }
    compiled = CompileResult(
        request_digest=request_digest,
        spec=spec,
        status=status,
        alternatives=alternatives,
        report=report,
        stop_reason=cutoff or (search_stop if status == "partial" else None),
        warnings=tuple(filter(None, ("quality_unreliable" if not quality_reliable else None,))),
    )
    assert_no_secrets(compiled.model_dump(mode="json"), provider.models.values())
    await state_store.checkpoint("compile_result", compiled.model_dump(mode="json"))
    await event({"stage": "completed", "status": status, "alternatives": len(alternatives)})
    return compiled


async def _development(
    spec,
    space,
    history,
    reference,
    baseline,
    rows,
    policy,
    context,
    measure,
    bound,
    available,
    state,
    key,
    *,
    conditional_provenance=None,
):
    from .conditional_candidates import direct_baselines

    conditional_provenance = conditional_provenance or {}

    decision = await state.checkpoint(key)
    if decision is None:
        measured = {m.key for m in history}
        programs = [p for p in space if p.digest != reference.digest and p.digest in measured]
        baselines = {p.digest for p in direct_baselines(spec, space)}
        ranked = finalists(
            history,
            baseline,
            policy,
            space,
            limit=len(space),
            selection_v2=True,
            bounds=context.bounds(),
        )
        order = {m.key: i for i, m in enumerate(ranked)}
        programs.sort(
            key=lambda p: (
                p.digest not in baselines,
                p.digest not in conditional_provenance and p.version == "function-plan-v5",
                order.get(p.digest, len(order)),
                p.digest,
            )
        )
        programs = programs[: 12 + len(baselines)]
        pending = []
        for p in [reference, *programs]:
            phase = (
                "reference:development" if p.digest == reference.digest else "search:development"
            )
            cached = await state.checkpoint(
                "aggregate:" + digest([p.digest, [e["input"] for e in rows], phase])
            )
            pending.append((p.digest, None if cached else bound(p, len(rows), baseline)))
        chosen, _ = planning.admit_in_rank_order(pending, await available())
        if reference.digest not in chosen:
            raise LocalStateError("call_limit")
        decision = await state.checkpoint(
            key, {"plans": [k for k in chosen if k != reference.digest]}
        )
    baseline = await measure(reference, rows, "reference:development")
    by_key = {p.digest: p for p in space}
    values = [await measure(by_key[k], rows, "search:development") for k in decision["plans"]]
    return values, baseline


async def _feedback(
    request,
    prepared,
    transport,
    state,
    models,
    space,
    history,
    baseline,
    training_reference,
    measurements,
    measure,
    bound,
    available,
    context,
    event,
):
    from .conditional_candidates import (
        admission_rejection,
        direct_baselines,
        templates_v2,
    )
    from .conditional_gates import baseline_evidence, generate
    from .constraint_feedback import eligible_parent
    from .datasets import nested
    from .feature_catalog import build_catalog, catalog_evidence
    from .feedback import propose_feedback
    from .feedback_admission import (
        admitted_usd,
        baseline_record,
        ceiling_reached,
        measured_bound_usd,
    )
    from .feedback_evidence import FeedbackEvidence, new_section
    from .feedback_search import run_feedback

    spec, train, development = prepared.spec, prepared.train, prepared.development
    policy, semantics = request.preferences, request.semantics
    task_mode = bool(spec.evaluation and spec.evaluation.metric and semantics.task_metrics_enabled)
    guided = bool(
        semantics.constraint_guided_feedback
        and semantics.selection_uncertainty
        and policy.metric_constraints
        and spec.evaluation
        and spec.evaluation.metric in {"binary_f1", "value_weighted_recall"}
    )
    feedback_train = nested(train, (96 if guided else 32,))[0] if task_mode else train
    catalog = build_catalog(
        [e for e in train if e.get("role", "training") == "training"], spec.input_schema
    )
    provenance, diagnostics, template_cache = {}, {}, []
    if semantics.conditional_workflows_enabled and task_mode:
        saved = await state.checkpoint("conditional_templates:v2")
        if saved is None:
            costs = {m.key: m.cost for m in history if m.cost is not None}
            baselines = []
            for program in direct_baselines(spec, space):
                evidence = baseline_evidence(
                    spec.evaluation,
                    train,
                    [
                        o
                        for phase in ("reference:train", "search:structural")
                        for o in measurements.observations.get((program.digest, phase), [])
                    ],
                    v2=True,
                    semantics=semantics.evaluation_semantics,
                )
                if evidence.stats and program.digest in costs:
                    baselines.append((program, costs[program.digest], evidence))
            baselines.sort(key=lambda item: (item[1], item[0].digest))
            generated = generate(
                spec,
                train,
                baselines,
                seed=str(request.seed),
                classes=context.classes,
                v2=True,
                objective=policy.objective,
            )
            built = templates_v2(spec, {p.digest: p for p in space}, generated["gates"])
            diagnostics = {
                "catalog": catalog_evidence(generated["catalog"]),
                "pairing": generated["pairing"],
                "finding": generated.get("finding"),
                "templates": len(built),
                "rejected_gates": [
                    {k: v for k, v in item.items() if k in {"pointer", "reason"}}
                    for item in generated["rejected"]
                ],
                "gates": [
                    {"template": g.get("template"), "predicate": g.get("predicate")}
                    for g in generated["gates"]
                ],
            }
            if not costs:
                diagnostics["pricing"] = "unknown_prices_no_cost_ordered_templates"
            saved = await state.checkpoint(
                "conditional_templates:v2",
                {
                    "plans": [p.model_dump(mode="json") for p, _ in built],
                    "provenance": {p.digest: value for p, value in built},
                    "diagnostics": diagnostics,
                },
            )
        template_cache = [Plan.model_validate(p) for p in saved["plans"]]
        provenance.update(saved["provenance"])
        diagnostics.update(saved["diagnostics"])
    elif semantics.conditional_workflows_enabled:
        diagnostics.update(finding="labeled_task_metric_required", templates=0, gates=[])

    def templates(parent):
        offered = template_cache[:2]
        del template_cache[:2]
        return [] if guided else offered

    feedback_evidence = None
    if task_mode and semantics.selection_uncertainty:
        section = new_section(spec.evaluation)

        async def persist(value):
            await state.checkpoint("feedback_evidence:" + digest(value), value)

        feedback_evidence = FeedbackEvidence(
            spec, policy, training_reference, [*history, baseline], section, persist
        )

    async def rejected(candidate, reason):
        await event({"stage": "feedback", "candidate": candidate, "reason": reason})

    async def propose(parent, rows, observations, round_index, parent_index):
        return await propose_feedback(
            spec,
            parent,
            rows,
            observations,
            _Calls(transport, "reflection"),
            sorted(
                {key for key in request.roles.candidates if "chat" in models[key].capabilities}
                | {c.model for c in spec.calls}
            ),
            prepared.primitives,
            model=request.roles.reflection,
            round_index=round_index,
            parent_index=parent_index,
            objective=policy.objective,
            conditional=semantics.conditional_workflows_enabled,
            reference_syntax=True,
            strict_schemas=True,
            include_registry=True,
            registry_version=(semantics.feedback_admission or {}).get("registry"),
            on_invalid=rejected,
            checkpoint=state.checkpoint,
            semantics=semantics.evaluation_semantics,
            effective_native_edits=True,
            feedback_scope=semantics.feedback_admission.get("feedback_scope")
            if semantics.feedback_admission
            else None,
            constraint_guided={
                **feedback_evidence.guidance(round_index, parent_index),
                "narrow_scope": True,
            }
            if guided and feedback_evidence
            else None,
        )

    # Development comparators are reserved before reflection. Cached complete
    # aggregates cost no new admission, just as in the hosted batch adapter.
    reserved = []
    if task_mode and development:
        programs = [prepared.reference, *direct_baselines(spec, space)]
        ranked = finalists(
            history,
            baseline,
            policy,
            space,
            limit=len(space),
            selection_v2=True,
            bounds=context.bounds(),
        )
        for measurement in ranked:
            program = next((p for p in space if p.digest == measurement.key), None)
            if program is not None and program.version != "function-plan-v5":
                programs.append(program)
                break
        for program in {p.digest: p for p in programs}.values():
            phase = (
                "reference:development"
                if program.digest == prepared.reference.digest
                else "search:development"
            )
            key = "aggregate:" + digest([program.digest, [e["input"] for e in development], phase])
            if await state.checkpoint(key) is None:
                reserved.append(bound(program, len(development), baseline))
    admission = semantics.feedback_admission
    cap_record = None
    if admission and request.limits.max_cost_usd is not None:
        cap_record = await state.checkpoint("feedback_admission:v1")
        if cap_record is None:
            usage = await state.usage()
            if usage.known_cost_usd is None:
                raise LocalStateError("price_required")
            cap_record = await state.checkpoint(
                "feedback_admission:v1",
                baseline_record(
                    admission["pricing"],
                    usage.known_cost_usd,
                    request.limits.max_cost_usd,
                    admission["cap_fraction"],
                ),
            )

    async def feedback_available():
        value = planning.without_reserve(await available(), reserved)
        if cap_record is not None:
            usage = await state.usage()
            if usage.known_cost_usd is None:
                raise LocalStateError("price_required")
            if ceiling_reached(
                usage.known_cost_usd,
                cap_record["baseline_usd"],
                cap_record["ceiling_usd"],
            ):
                value = replace(value, usd="0")
        return value

    def candidate_bound(program, count):
        value = bound(program, count, baseline)
        if admission:
            money = admitted_usd(
                measured_bound_usd(
                    baseline.cost,
                    program_attempt_bound(program, spec),
                    len(spec.calls),
                    count,
                ),
                value.money,
            )
            value = replace(value, usd=str(money) if money is not None else None)
        return value

    reflection = models[request.roles.reflection]
    reflection_money = (
        (
            Decimal(reflection.context_length) * reflection.prices.input_per_million
            + Decimal(reflection.max_output_tokens) * reflection.prices.output_per_million
        )
        / Decimal(1_000_000)
        if reflection.prices is not None
        else None
    )

    def pipeline_bound(parent, training_count, development_count):
        value = candidate_bound(parent, training_count + development_count)
        money = (
            value.money + reflection_money
            if value.money is not None and reflection_money is not None
            else None
        )
        return replace(
            value,
            attempts=value.attempts + 1,
            output_tokens=value.output_tokens + reflection.max_output_tokens,
            usd=str(money) if money is not None else None,
            seconds=value.seconds + 60 if value.seconds is not None else None,
        )

    async def emit(**value):
        await event(
            {
                "stage": "feedback",
                "kind": value["kind"],
                "reason": value["reason"],
                "candidate": (value.get("plan") or value["parent"]).digest,
            }
        )

    result = await run_feedback(
        space,
        history,
        feedback_train,
        development,
        measure=measure,
        propose=propose,
        templates=templates,
        observations=lambda p, phase: measurements.observations.get((p.digest, phase), []),
        available=feedback_available,
        pipeline_bound=pipeline_bound,
        candidate_bound=candidate_bound,
        checkpoint=state.checkpoint,
        rank=lambda rows: finalists(
            [*history, *rows],
            baseline,
            policy,
            space,
            limit=len(space),
            selection_v2=True,
            bounds=context.bounds(),
            exclude_violations=True,
        ),
        emit=emit,
        eligible=eligible_parent,
        admit=lambda child: admission_rejection(child, catalog, spec),
        simulated=lambda child: child.digest in provenance,
        on_parent_measured=feedback_evidence.parent_measured if feedback_evidence else None,
        on_child_measured=feedback_evidence.child_measured if feedback_evidence else None,
    )
    return result, provenance, diagnostics


def _qualify_conditionals(
    spec, space, history, baseline, observations, policy, seed, context, provenance
):
    from .conditional_qualification import qualify, requires_qualification
    from .search import original_plan

    reference = original_plan(spec)
    measured = {m.key: m for m in history}
    conditional = [p for p in space if p.digest in measured and requires_qualification(p, spec)]
    recorded = {p.digest: observations.get((p.digest, "search:development"), []) for p in space}
    recorded[reference.digest] = observations.get((reference.digest, "reference:development"), [])
    measured.setdefault(reference.digest, baseline)
    records = {
        p.digest: qualify(
            p,
            spec,
            space,
            measured,
            recorded[p.digest],
            objective=policy.objective,
            admitted=len(conditional),
            seed=str(seed),
            baseline_observations=recorded,
            classes=context.classes,
            training_rate=((provenance.get(p.digest) or {}).get("training") or {}).get(
                "escalation_rate"
            ),
        )
        for p in conditional
    }
    return [
        m for m in history if m.key not in records or records[m.key]["meaningfully_conditional"]
    ], records
