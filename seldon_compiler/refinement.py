"""Bounded GEPA and task-metric refinement through awaited caller callbacks.

The shared runtime owns provider errors. Durable yielding and local admission
cutoffs are explicit exception seams; no platform service is imported here.
"""

import asyncio
import concurrent.futures
import copy
import threading

from seldon_runtime.provider_error import ProviderError

from .contracts import Plan, digest
from .evaluators import evaluate
from .task_metrics import VALUE_SEMANTICS, evaluate_task, refinement_rows


class _RefinementExit(BaseException):
    """Carry control flow past GEPA's ordinary candidate-failure handler."""

    def __init__(self, cause):
        self.cause = cause


class _Submission:
    def __init__(self, coroutine):
        self.coroutine = coroutine
        self.started = False
        self.cancelled = False
        self.finished = threading.Event()
        self.future = None


class _AsyncBridge:
    """Join the actual coroutine cleanup, not just the cancelled thread Future.

    run_coroutine_threadsafe().cancel() marks that Future done before the async
    task's finally blocks have finished. Each submission therefore acknowledges
    completion separately; its optimizer thread cannot exit ahead of settlement.
    """

    def __init__(self, loop, escaping):
        self.loop, self.escaping = loop, escaping
        self.lock = threading.Lock()
        self.closed = False
        self.submissions = set()

    def _cancel(self, submission):
        with self.lock:
            submission.cancelled = True
            if not submission.started:
                submission.coroutine.close()
                submission.finished.set()
            submission.future.cancel()

    def close(self):
        with self.lock:
            self.closed = True
            submissions = list(self.submissions)
        for submission in submissions:
            self._cancel(submission)

    def __call__(self, coroutine):
        submission = _Submission(coroutine)

        async def awaited():
            with self.lock:
                if submission.cancelled:
                    raise asyncio.CancelledError
                submission.started = True
            try:
                return await coroutine
            finally:
                submission.finished.set()

        with self.lock:
            if self.closed:
                coroutine.close()
                raise _RefinementExit(asyncio.CancelledError())
            self.submissions.add(submission)
            submission.future = asyncio.run_coroutine_threadsafe(awaited(), self.loop)
        try:
            return submission.future.result(timeout=60)
        except self.escaping as cause:
            raise _RefinementExit(cause) from cause
        except concurrent.futures.CancelledError as cause:
            raise _RefinementExit(asyncio.CancelledError()) from cause
        except TimeoutError:
            self._cancel(submission)
            raise
        finally:
            # Only the GEPA worker thread blocks here. The event loop remains
            # available to complete cancellation/settlement before returning.
            submission.finished.wait()
            with self.lock:
                self.submissions.discard(submission)


async def refine(
    parent,
    spec,
    train,
    development,
    expected,
    execute_one,
    reflect,
    *,
    seed=7,
    score=None,
    assessment=None,
    task_metrics=False,
    isolated=False,
    policy=None,
    semantics=None,
    span_grounding=False,
    effective_native_edits=False,
    pending_exceptions=(),
    terminal_exceptions=(),
    evaluate_task_fn=None,
):
    if task_metrics and spec.evaluation and spec.evaluation.metric:
        return await refine_task(
            parent,
            spec,
            train,
            development,
            execute_one,
            reflect,
            seed=seed,
            isolated=isolated,
            policy=policy,
            semantics=semantics,
            span_grounding=span_grounding,
            effective_native_edits=effective_native_edits,
            pending_exceptions=pending_exceptions,
            terminal_exceptions=terminal_exceptions,
            evaluate_task_fn=evaluate_task_fn,
        )
    components = editable_texts(parent, effective_native_edits=effective_native_edits)
    if not components:
        return []
    import gepa
    from gepa.core.adapter import EvaluationBatch

    calls, proposals = 0, 0
    bridge = _AsyncBridge(asyncio.get_running_loop(), pending_exceptions + terminal_exceptions)

    def build(texts):
        return apply_texts(parent, texts, effective_native_edits=effective_native_edits)

    class Adapter:
        def evaluate(self, batch, candidate, capture_traces=False):
            nonlocal calls
            outputs, scores, traces = [], [], []
            semantic, skipped = [], []
            plan = build(candidate)
            for item in batch:
                if calls >= 64:
                    raise ValueError("refinement_budget_exhausted")
                calls += 1
                output, value, feedback, skip = None, None, None, None
                try:
                    result, _ = bridge(execute_one(plan, item, "gepa:evaluate"))
                    output = result.output
                except ProviderError as exc:
                    skip = "quota" if exc.code in {"rate_limited", "quota"} else "execution"
                except (ValueError, TimeoutError):
                    skip = "execution"
                if skip is None:
                    try:
                        if assessment:
                            judged = bridge(
                                assessment(
                                    item["input"], output, expected.get(digest(item["input"]))
                                )
                            )
                            value, feedback = float(judged["passed"]), judged["feedback"]
                        else:
                            value = (
                                bridge(
                                    score(
                                        item["input"], output, expected.get(digest(item["input"]))
                                    )
                                )
                                if score
                                else evaluate(
                                    spec.evaluator, output, expected.get(digest(item["input"]))
                                )
                            )
                    except ProviderError:
                        skip = "judge_http"
                    except ValueError as exc:
                        skip = "unresolved" if str(exc) == "evaluation_unresolved" else "unresolved"
                if skip is None:
                    semantic.append(float(value))
                    scores.append(float(value))
                else:
                    skipped.append(skip)
                    # GEPA 0.1.4 sums one float per example and cannot omit one.
                    # NaN keeps the batch aligned without counting the gap as a failure.
                    scores.append(float("nan"))
                outputs.append(output)
                traces.append(
                    {
                        "input": item["input"],
                        "reference_output" if spec.evaluation else "expected": expected.get(
                            digest(item["input"])
                        ),
                        **({"feedback": feedback} if feedback is not None else {}),
                        "actual": output,
                        "error": skip,
                    }
                )
            batch_result = EvaluationBatch(
                outputs=outputs, scores=scores, trajectories=traces if capture_traces else None
            )
            if skipped:
                batch_result.deferral = {
                    "reason": "partial_semantic_batch",
                    "semantic_scores": semantic,
                    "skipped": skipped,
                }
            return batch_result

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {
                k: [
                    {
                        "original_contract": {
                            "calls": [c.model_dump() for c in spec.calls],
                            "bindings": [b.model_dump() for b in spec.bindings],
                            "output_schema": spec.output_schema,
                        },
                        **t,
                    }
                    for t in (eval_batch.trajectories or [])[:4]
                ]
                for k in components_to_update
            }

        def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
            nonlocal proposals
            if proposals >= 2:
                raise ValueError("refinement_proposal_limit")
            proposals += 1
            result = bridge(
                reflect(
                    {
                        "components": candidate,
                        "feedback": reflective_dataset,
                        "editable": components_to_update,
                    },
                    proposals,
                )
            )
            texts = result.get("components", {})
            if set(texts) != set(components_to_update):
                raise ValueError("invalid_prompt_mutation")
            build({**candidate, **texts})
            return texts

    def optimize():
        return gepa.optimize(
            seed_candidate=components,
            trainset=train[:16],
            valset=development[:8],
            adapter=Adapter(),
            max_metric_calls=64,
            reflection_minibatch_size=3,
            use_merge=False,
            use_cloudpickle=False,
            display_progress_bar=False,
            stop_callbacks=lambda _: proposals >= 2 or calls >= 64,
            seed=seed,
            raise_on_exception=False,
        )

    worker = asyncio.create_task(asyncio.to_thread(optimize))
    try:
        try:
            result = await asyncio.shield(worker)
        except _RefinementExit as escaped:
            # Re-raise the optimizer's own exception with its original cause intact.
            raise escaped.cause  # noqa: B904
    finally:
        bridge.close()
        # Cancelling the await does not stop a thread. Keep this loop alive until
        # callbacks have settled and the real optimizer has exited, including
        # repeated cancellation while the provider is draining its ledger.
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except BaseException:
                if worker.done():
                    break
        if not worker.cancelled():
            worker.exception()
    plans = [build(candidate) for candidate in result.candidates]
    return list({p.digest: p for p in plans if p.digest != parent.digest}.values())[:2]


def _text_fields(plan, *, effective_native_edits=False):
    for index, step in enumerate(plan.steps):
        if step.op in {"llm", "choice"}:
            if (
                effective_native_edits
                and step.op == "choice"
                and step.config.get("view") == "bindings"
            ):
                continue
            yield (
                step.id,
                (index, "prompt"),
                step.prompt
                or "Follow the original instructions exactly; return the required JSON.",
            )
        elif step.op == "extract" and step.config.get("mode") == "spans":
            for label, description in step.config["labels"].items():
                yield f"{step.id}/label/{label}", (index, "config", "labels", label), description
        elif step.op == "extract" and "label_descriptions" in step.config:
            for field, labels in step.config["label_descriptions"].items():
                for label, description in labels.items():
                    yield (
                        f"{step.id}/class/{field}/{label}",
                        (index, "config", "label_descriptions", field, label),
                        description,
                    )
        elif step.op == "extract" and step.config.get("mode") == "records":
            for collection, schema in step.config["schema"]["properties"].items():
                for field, definition in schema["items"]["properties"].items():
                    yield (
                        f"{step.id}/record/{collection}/{field}",
                        (
                            index,
                            "config",
                            "schema",
                            "properties",
                            collection,
                            "items",
                            "properties",
                            field,
                            "description",
                        ),
                        definition.get("description", field),
                    )


def editable_texts(plan, *, effective_native_edits=False):
    return {
        key: value
        for key, _, value in _text_fields(plan, effective_native_edits=effective_native_edits)
    }


def apply_texts(parent, texts, *, effective_native_edits=False):
    fields = list(_text_fields(parent, effective_native_edits=effective_native_edits))
    if set(texts) != {key for key, _, _ in fields} or any(
        not isinstance(t, str) or not t.strip() or len(t) > (1024 if len(path) > 2 else 16384)
        for key, path, _ in fields
        for t in [texts[key]]
    ):
        raise ValueError("invalid_prompt_mutation")
    value = copy.deepcopy(parent.model_dump())
    for key, path, _ in fields:
        target = value["steps"]
        for part in path[:-1]:
            target = target[part]
        target[path[-1]] = texts[key]
        if path[-1] == "prompt":
            value["steps"][path[0]]["instruction_mode"] = "append_instruction"
    return Plan.model_validate(value)


def satisfies_constraints(measured, baseline, policy):
    """AC-S06: a refinement child must keep every declared metric constraint."""
    if policy is None:
        return True
    metrics = measured.get("metrics", {})
    reference = baseline.get("metrics", {})
    for constraint in policy.metric_constraints:
        value = metrics.get(constraint.metric)
        if value is None:
            return False
        bounds = [(constraint.minimum, True), (constraint.maximum, False)]
        for ratio, lower in (
            (constraint.reference_min_ratio, True),
            (constraint.reference_max_ratio, False),
        ):
            if ratio is not None and reference.get(constraint.metric) is not None:
                bounds.append((reference[constraint.metric] * ratio, lower))
        if any(
            bound is not None and (value < bound if lower else value > bound)
            for bound, lower in bounds
        ):
            return False
    return True


async def refine_task(
    parent,
    spec,
    train,
    development,
    execute_one,
    reflect,
    *,
    seed=7,
    isolated=False,
    policy=None,
    semantics=None,
    span_grounding=False,
    effective_native_edits=False,
    pending_exceptions=(),
    terminal_exceptions=(),
    evaluate_task_fn=None,
):
    """Two bounded proposals; aggregate objective utility decides acceptance.

    Only training trajectories reach reflection. Confirmation is excluded even if
    a caller passes mixed rows. Legacy runs validate proposals on development
    rows. ``isolated`` (report-selection-v2, E09) instead accepts on a seeded,
    training-only validation subset, so development stays unseen by search.
    """
    from .task_metrics import objective_utility

    if isolated:
        labeled = [
            r
            for r in refinement_rows(train, role="training", seed=seed, limit=len(train))
            if r.get("labeled")
        ]
        validation = labeled[::2][:8]
        training = [r for r in labeled if r not in validation][:16]
    else:
        training = [
            r
            for r in refinement_rows(train, role="training", seed=seed, limit=16)
            if r.get("labeled")
        ]
        validation = [
            r
            for r in refinement_rows(development, role="development", seed=seed, limit=8)
            if r.get("labeled")
        ]
    components = editable_texts(parent, effective_native_edits=effective_native_edits)
    if not training or not validation or not components:
        return []
    calls = 0
    cohort = digest(
        [
            {k: r.get(k) for k in ("input", "expected", "weight", "value", "group")}
            for r in validation
        ]
    )

    async def measure(plan, rows, role):
        nonlocal calls
        observations, trajectories = [], []
        for row in rows:
            if calls >= 64:
                raise ValueError("refinement_budget_exhausted")
            calls += 1
            observation = {
                "label": row["expected"],
                "weight": row.get("weight", 1),
                "value": row.get("value"),
                "role": role,
            }
            if span_grounding and spec.evaluation.metric == "span_f1":
                from .task_metrics import span_source

                try:
                    observation["source_text"] = span_source(spec.evaluation, row["input"])
                except ValueError:
                    observation["status"] = "unresolved"
            try:
                result, _ = await execute_one(plan, row, "task_refinement:evaluate")
                observation["prediction"] = result.output
            except pending_exceptions + terminal_exceptions:
                raise
            except (ProviderError, ValueError, TimeoutError):
                observation["status"] = "execution_failure"
            observations.append(observation)
            trajectories.append({"input": row["input"], "expected": row["expected"], **observation})
        return (
            (evaluate_task_fn or evaluate_task)(
                spec.evaluation,
                observations,
                cohort=cohort,
                role=role,
                **({"semantics": semantics} if semantics in VALUE_SEMANTICS else {}),
            ),
            trajectories,
        )

    validation_role = "training" if isolated else "development"
    baseline, _ = await measure(parent, validation, validation_role)
    _, feedback = await measure(parent, training, "training")
    accepted = []
    for proposal in range(1, 3):
        if calls + len(validation) > 64:
            break
        response = await reflect(
            {
                "components": components,
                "editable": list(components),
                "objective": {
                    "metric": spec.evaluation.metric,
                    "positive_label": spec.evaluation.positive_label,
                },
                "feedback": feedback[:16],
            },
            proposal,
        )
        child = apply_texts(
            parent, response.get("components", {}), effective_native_edits=effective_native_edits
        )
        measured, _ = await measure(child, validation, validation_role)
        child_utility, parent_utility = objective_utility(measured), objective_utility(baseline)
        if (
            measured["complete"]
            and child_utility is not None
            and baseline["complete"]
            and parent_utility is not None
            and child_utility > parent_utility
            and satisfies_constraints(measured, baseline, policy)
        ):
            accepted.append(child)
    return list({p.digest: p for p in accepted if p.digest != parent.digest}.values())
