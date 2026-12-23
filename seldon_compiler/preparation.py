"""Freeze local inputs and shared production recipes before search or confirmation."""

from __future__ import annotations

from dataclasses import dataclass

from seldon_runtime.executor import validate_inputs
from seldon_runtime.native_adapter import validate_native_config
from seldon_runtime.output_budget import MARKER, resolve
from seldon_runtime.program_validation import validate_program

from .compile_contract import validate_judge
from .context_fit import ChunkFit, corpus_rows
from .contracts import FunctionSpec, Plan, canonical, digest
from .datasets import nested, partition
from .evaluator_inference import infer_evaluator, inference_required
from .frozen_options import dataset_layout
from .generation import (
    PLANNED_GENERATION_VERSIONS,
    SIMPLE_GENERATION_VERSION,
    customer_length_floor,
    generate_native,
    split_native,
)
from .local_provider import prepare_invocation, prepare_request
from .qualification import ensure_evaluation_isolation, evaluation_exclusions
from .recipes import predefined
from .run_files import assert_no_secrets
from .search import candidates
from .simple_dataset import minimum_rows, scaled_sizes, target_sizes
from .task_metrics import measurement_rows, training_spec


def candidate_primitives(candidates, models):
    """Native primitives for configured candidate models.

    ``qualified_pin`` is the operator-declared model revision, the local equivalent
    of the hosted pin that planner registries record for each primitive. Without it
    a local run with a native candidate and a construction role raised ``KeyError``
    while building the proposal payload, after dataset generation had been paid for.
    """
    return [
        {
            "model": key,
            "upstream_model": models[key].upstream_model,
            "qualified_pin": models[key].revision,
            "kind": kind,
            "modes": list(models[key].native_modes),
            "answers": list(models[key].native_answers),
            "max_levels": models[key].native_max_levels,
        }
        for key in candidates
        for kind in ("choice", "extract")
        if kind in models[key].capabilities
    ]


@dataclass
class PreparedCompilation:
    spec: FunctionSpec
    reference: Plan
    space: list[Plan]
    train: list[dict]
    development: list[dict]
    selection: list[dict]
    calibration: list[dict]
    final: list[dict]
    primitives: list[dict]
    contexts: dict[str, int]
    fit: ChunkFit | None
    kernel_source: dict | None = None
    task_proof: dict | None = None
    input_admission: dict | None = None

    @property
    def screens(self):
        return nested(self.train)


class _Calls:
    def __init__(self, transport, role):
        self.transport, self.role = transport, role

    async def call(self, model, payload, *, operation):
        receipt = await self.transport.invoke(
            model, payload, role=self.role, operation_id=operation
        )
        if receipt.response.error:
            from .generation_planning import ReceivedProviderError

            raise ReceivedProviderError(
                receipt.response.error,
                accounting_state="settled" if receipt.cost_usd is not None else "unknown",
            )
        return receipt.response.output


def _generation_failure(error):
    from .generation_planning import ReceivedProviderError, received_disposition
    from .local_provider import ProviderCallError

    if isinstance(error, ReceivedProviderError):
        return received_disposition(error)
    if isinstance(error, ProviderCallError) and error.dispatched is True:
        status = getattr(error, "upstream_status", None)
        if type(status) is int and (status in {408, 429, 504} or 500 <= status < 600):
            return "transient"
    return "fatal"


def _dataset_layout(request, spec):
    """One layout calculation for preflight and resolved preparation."""
    labeled = measurement_rows(spec, request.seed, stratify=True)
    proof_rows = (80 if labeled["confirmation"] else 16) if labeled else None
    layout = dataset_layout(
        request.semantics.optimizer_contract_version,
        report=True,
        fixture=False,
        evaluation=spec.evaluation is not None,
        proof_rows=proof_rows,
    )
    sizes = [
        layout["phases"][key]
        for key in ("train", "development", "selection", "calibration", "final")
    ]
    if not labeled:
        sizes[0] = request.dataset.training_target
        if request.semantics.generation_version == SIMPLE_GENERATION_VERSION:
            # dataset-v7 sizes its splits from the task shape, not training_target.
            sizes = list(target_sizes(spec))
    return labeled, sizes


def check_supplied_partition(request):
    """Reject an impossible supplied partition before any paid call; no I/O.

    Authored metric/example roles survive evaluator inference, so the supplied rows
    must exactly fill the frozen layout before anything is spent inferring a rubric.
    """
    source = request.spec.model_dump(mode="json", exclude_none=True)
    if (
        request.semantics.input_admission_policy is not None
        and request.dataset.inputs is not None
        and (
            not source.get("evaluation_pending")
            or (request.spec.evaluation and request.spec.evaluation.metric)
        )
    ):
        _labeled, provided_sizes = _dataset_layout(request, request.spec)
        partition(list(request.dataset.inputs), provided_sizes, request.seed, exact=True)


async def prepare(request, transport, state_store, *, on_event=None):
    models = transport.models
    assert_no_secrets(request.model_dump(mode="json"), models.values())
    from .input_admission import validate_evaluation_inputs, validate_provided_inputs

    validate_evaluation_inputs(request.spec, policy=request.semantics.input_admission_policy)
    validate_provided_inputs(
        request.spec,
        request.dataset.inputs,
        policy=request.semantics.input_admission_policy,
    )
    source = request.spec.model_dump(mode="json", exclude_none=True)
    check_supplied_partition(request)
    if inference_required(source):
        if request.roles.evaluator is None:
            raise ValueError("evaluation_model_required")
        source = await infer_evaluator(
            source,
            _Calls(transport, "evaluator"),
            model=request.roles.evaluator,
            task_metrics=True,
            **(
                {"input_admission_policy": request.semantics.input_admission_policy}
                if request.semantics.input_admission_policy is not None
                else {}
            ),
        )
    spec = FunctionSpec.model_validate(source)
    validate_judge(spec, request.roles)
    labeled, sizes = _dataset_layout(request, spec)
    from .task_proof import adjust_sizes, effective_policy

    proof_policy = (
        effective_policy(request.semantics.task_proof_policy, sizes, labeled=bool(labeled))
        if request.dataset.inputs is None
        else None
    )
    task_proof = None
    input_rejections = None
    generated_attempts = 0
    input_admission = None
    excluded = evaluation_exclusions(spec, [])

    async def event(value):
        nonlocal task_proof, input_rejections, generated_attempts
        if "task_proof" in value:
            task_proof = dict(value["task_proof"])
        if "input_rejections" in value:
            input_rejections = dict(value["input_rejections"])
        if "generated_attempts" in value:
            generated_attempts = value["generated_attempts"]
        if on_event is not None:
            await on_event(value)

    saved = await state_store.checkpoint(
        "prepared_dataset:v1:" + digest(request.model_dump(mode="json"))
    )
    if saved is not None:
        rows, sizes = saved["rows"], saved["sizes"]
        task_proof = saved.get("task_proof")
        input_admission = saved.get("input_admission")
        if "input_rejections" in saved:
            await event({"input_rejections": saved["input_rejections"]})
    elif request.dataset.inputs is not None:
        rows = list(request.dataset.inputs)
    else:
        if request.roles.generation is None:
            raise ValueError("generation_model_required")
        target = models[request.roles.generation]
        budgeted = request.semantics.generation_version in PLANNED_GENERATION_VERSIONS
        adaptive = request.semantics.generation_version == "dataset-v5"
        generation_plan = None
        if budgeted:
            from .generation_planning import LEGACY_VERSION, build, validate

            key = "generation_plan:v1:" + digest(request.model_dump(mode="json"))
            generation_plan = await state_store.checkpoint(key)
            if generation_plan is None:
                generation_plan = build(
                    spec,
                    training_spec(spec, request.seed, stratify=True),
                    lambda payload: resolve(
                        payload,
                        target,
                        spec.output_token_policy,
                        body=lambda value, _target: value,
                        estimator_for=lambda _target: None,
                    ),
                    version=request.semantics.generation_plan_version or LEGACY_VERSION,
                )
                generation_plan = await state_store.checkpoint(key, generation_plan)
            validate(generation_plan, spec)
            if generation_plan["version"] != (
                request.semantics.generation_plan_version or LEGACY_VERSION
            ):
                raise ValueError("generation_plan_invalid")
        minimum = list(sizes)
        if adaptive and not labeled:
            minimum[0] = request.dataset.training_minimum
        rows = await generate_native(
            spec,
            sum(sizes),
            _Calls(transport, "generation"),
            event,
            run_id=digest(request.model_dump(mode="json")),
            resolve_model=lambda: request.roles.generation,
            classify_failure=_generation_failure if budgeted else lambda _: "fatal",
            request_bytes=lambda payload: len(canonical(prepare_request(target, payload)).encode()),
            concurrency=request.limits.max_concurrency,
            excluded=excluded,
            version=request.semantics.generation_version,
            exact=True,
            length_floor=customer_length_floor(training_spec(spec, request.seed, stratify=True)),
            private_exclusions=True,
            sampling_seed=request.seed,
            minimum_total=sum(minimum)
            if adaptive
            else minimum_rows(sizes)
            if request.semantics.generation_version == SIMPLE_GENERATION_VERSION
            else None,
            required_family_count=max(1, sum(n > 0 for n in sizes)),
            generation_plan=generation_plan,
            **({"task_proof_policy": proof_policy} if proof_policy else {}),
            **(
                {"input_admission_policy": request.semantics.input_admission_policy}
                if request.semantics.input_admission_policy is not None
                else {}
            ),
        )
        if proof_policy:
            sizes = adjust_sizes(sizes, len(rows), policy=proof_policy)
        elif adaptive:
            if not sum(minimum) <= len(rows) <= sum(sizes):
                raise ValueError("insufficient_evidence")
            sizes[0] -= sum(sizes) - len(rows)
        elif request.semantics.generation_version == SIMPLE_GENERATION_VERSION:
            sizes = list(scaled_sizes(sizes, len(rows)))
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("input"), dict):
            raise ValueError("insufficient_evidence")  # noqa: TRY004 - stable public error code
        validate_inputs(spec, row["input"])
    ensure_evaluation_isolation(rows, excluded, [])
    if request.dataset.inputs is not None or proof_policy:
        train, development, selection, calibration, final = partition(
            rows, sizes, request.seed, exact=True
        )
    else:
        train, development, selection, calibration, final = split_native(
            rows,
            sizes,
            request.seed,
            version=request.semantics.generation_version,
            exact=True,
        )
    if labeled:
        train, development = labeled["training"], labeled["development"]
        final = [*final, *labeled["confirmation"]]
        if not train:
            raise ValueError("task_training_support_required")
    if request.semantics.input_admission_policy is not None:
        from .input_admission import summarize

        input_admission = input_admission or summarize(
            source="supplied" if request.dataset.inputs is not None else "generated",
            generated_attempts=generated_attempts,
            supplied_rows=len(request.dataset.inputs) if request.dataset.inputs is not None else 0,
            retained_rows=len(rows),
            rejections=input_rejections or {},
        )
        await event({"input_admission": input_admission})
    assert_no_secrets(rows, models.values())
    await state_store.checkpoint(
        "prepared_dataset:v1:" + digest(request.model_dump(mode="json")),
        {
            "rows": rows,
            "sizes": sizes,
            **({"task_proof": task_proof} if task_proof else {}),
            **({"input_rejections": input_rejections} if input_rejections is not None else {}),
            **({"input_admission": input_admission} if input_admission is not None else {}),
        },
    )

    def resolve_payload(payload, target, policy):
        if target.protocol != "openai-chat-completions":
            _, bounded, limit = prepare_invocation(target, {MARKER: policy, **payload})
            return bounded, len(canonical(bounded).encode()), limit
        bounded, count, limit = resolve(
            payload,
            target,
            policy,
            body=lambda value, _: value,
            estimator_for=lambda _: None,
        )
        prepare_request(target, bounded)
        return bounded, count, limit

    # Only explicitly configured candidate adapters enter search. Compiler roles
    # such as generation/judging still require chat models.
    primitives = candidate_primitives(request.roles.candidates, models)
    contexts = {key: model.context_length for key, model in models.items()}
    fit = ChunkFit(
        models,
        spec.output_token_policy,
        corpus_rows(spec),
        instruction_envelope=request.semantics.instruction_envelope,
        resolve_payload=resolve_payload,
    )
    smaller = [key for key in request.roles.candidates if "chat" in models[key].capabilities]
    space = candidates(
        spec,
        smaller,
        extra=predefined(
            spec,
            smaller,
            primitives,
            extended=True,
            chunking=True,
            contexts=contexts,
            null_policy=True,
            span_contract=request.semantics.span_recipes,
            fit=fit,
            native_kernels=request.semantics.native_kernels,
        ),
    )
    supported = []
    for plan in space:
        validate_program(plan, spec)
        try:
            for step in plan.steps:
                if step.op in {"choice", "extract"}:
                    validate_native_config(models[step.model], step.op, step.config)
        except ValueError:
            # Recipes share hosted semantics; a configured native adapter may
            # intentionally expose fewer modes or answer types.
            continue
        supported.append(plan)
    space = supported
    return PreparedCompilation(
        spec,
        space[0],
        space,
        train,
        development,
        selection,
        calibration,
        final,
        primitives,
        contexts,
        fit,
        task_proof=task_proof,
        input_admission=input_admission,
    )
