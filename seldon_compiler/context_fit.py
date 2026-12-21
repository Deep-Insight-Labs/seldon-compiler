"""Context fit is admission (capability-registry plan P0-C).

Search, chunk sizing and proposal validation decide whether a step fits a model
by building the real request (``executor.step_payload`` / ``_chunk_payload``) and
calling the supplied synchronous wire-admission resolver under the frozen policy.
There is no separate estimator: the legacy fixed 256-token overhead disagreed
with admission for label- and question-heavy payloads, so every chunked GLiNER
plan at 1,792 tokens failed ``context_measured_v2`` admission.

Static fit covers the corpus only (spec inputs plus evaluation examples). Serving
inputs are still decided by admission at dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol


class PayloadResolver(Protocol):
    """Synchronous dry-run admission; render and bound requests without provider I/O."""

    def __call__(self, payload: dict, target: Any, policy: str) -> tuple[dict, int, int]: ...


CHUNK_FIT_CONTRACT = "admission-v1"
CHUNK_CEILING = 16384
# Smallest chunk worth emitting; the legacy formula used the same floor.
CHUNK_MINIMUM = 256
MAX_CHUNKS = 16
# Admission failures that describe context capacity rather than an inexpressible request.
CAPACITY_REASONS = frozenset({"token_limit", "context_unverified"})


def chunk_fit_contract(row) -> str | None:
    """The run's frozen chunk-fit contract; ``None`` keeps the legacy formula."""
    value = ((row.get("budgets") or {}).get("quote") or {}).get("chunk_fit_contract")
    if value is not None and value != CHUNK_FIT_CONTRACT:
        raise ValueError("chunk_fit_contract_unsupported")
    return value


@dataclass(frozen=True)
class FitResult:
    fits: bool
    reason: str | None = None


def corpus_rows(spec):
    """Spec inputs plus evaluation example inputs: what ``longest_input_tokens`` reads."""
    rows = [spec.inputs]
    if spec.evaluation:
        rows.extend(example.input for example in spec.evaluation.examples)
    return [row for row in rows if isinstance(row, dict)]


def _admit(payload, target, policy, resolve_payload):
    from seldon_runtime.output_budget import ContextOverflow

    try:
        resolve_payload(payload, target, policy=policy)
    except ContextOverflow:
        return FitResult(False, "token_limit")
    except (ValueError, KeyError, TypeError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else "invalid_primitive_configuration"
        return FitResult(False, reason or "token_limit")
    return FitResult(True)


def step_fits(
    spec, step, target, rows, *, policy, instruction_envelope=None, resolve_payload: PayloadResolver
) -> FitResult:
    """Dry-run admission of one unchunked step for every row.

    A step whose inputs come from earlier stages cannot be rendered statically;
    it is reported as fitting and left to admission at dispatch.
    """
    from seldon_runtime.executor import step_payload

    for row in rows:
        try:
            payload = step_payload(
                spec, step, row, {}, {"input": row}, instruction_envelope=instruction_envelope
            )
        except ValueError as exc:
            if str(exc) == "missing_binding":
                return FitResult(True, "unverifiable")
            raise
        result = _admit(payload, target, policy, resolve_payload)
        if not result.fits:
            return result
    return FitResult(True)


def _source(step, row):
    from seldon_runtime.executor import resolve

    try:
        value = resolve(step.inputs[0], {"input": row})
    except ValueError:
        return None
    return value if isinstance(value, str) else None


def _chunks(text, size, pieces, token_boundary=None):
    """Chunk texts exactly as ``chunk_text`` would cut them, without its count cap."""
    from seldon_runtime.semantic import _token_chunk_spans

    from .recipes import chunk_overlap

    overlap = chunk_overlap(size)
    return [
        text[a:b]
        for a, b in _token_chunk_spans(
            text, size, overlap, pieces, limit=None, token_boundary=token_boundary
        )
    ]


@lru_cache(maxsize=64)
def _pieces(text, token_boundary=None):
    from seldon_runtime.semantic import _token_pieces

    return tuple(_token_pieces(text, token_boundary=token_boundary))


class _Corpus:
    """Rows with their source text and cached token pieces for one chunked step."""

    def __init__(self, step, rows, token_boundary=None):
        self.token_boundary = token_boundary
        self.rows = []
        for row in rows:
            text = _source(step, row)
            if text is not None:
                self.rows.append((row, text, list(_pieces(text, token_boundary))))

    def longest(self):
        return max((len(pieces) for _, _, pieces in self.rows), default=0)


def _chunk_request_fits(
    spec, step, target, row, chunk, policy, instruction_envelope, resolve_payload
):
    from seldon_runtime.executor import _chunk_payload, step_payload

    payload = step_payload(
        spec, step, row, {}, {"input": row}, instruction_envelope=instruction_envelope
    )
    return _admit(_chunk_payload(step, payload, {"text": chunk}), target, policy, resolve_payload)


def _fits_at(
    spec, step, target, corpus, size, policy, *, every_chunk, instruction_envelope, resolve_payload
):
    for row, text, pieces in corpus.rows:
        chunks = _chunks(text, size, pieces, corpus.token_boundary)
        if not every_chunk:
            # The longest rendered chunk dominates; other chunks are checked
            # once at the chosen size.
            chunks = [max(chunks, key=lambda c: len(c.encode()))]
        for chunk in chunks:
            if not _chunk_request_fits(
                spec, step, target, row, chunk, policy, instruction_envelope, resolve_payload
            ).fits:
                return False
    return True


def chunk_size(
    spec,
    step,
    target,
    rows,
    *,
    policy,
    ceiling=CHUNK_CEILING,
    minimum=CHUNK_MINIMUM,
    instruction_envelope=None,
    resolve_payload: PayloadResolver,
) -> int | None:
    """Largest token chunk size whose rendered chunk request passes admission.

    ``step`` is the chunked (``over``) step with its real labels or questions.
    ``None`` when even a ``minimum`` chunk does not fit.
    """
    corpus = _Corpus(step, rows, "utf8-v2" if policy == "context_measured_v3" else None)
    if not corpus.rows:
        return None
    ceiling = min(ceiling, max(minimum, corpus.longest()))
    if not _fits_at(
        spec,
        step,
        target,
        corpus,
        minimum,
        policy,
        every_chunk=False,
        instruction_envelope=instruction_envelope,
        resolve_payload=resolve_payload,
    ):
        return None
    low, high = minimum, ceiling
    while low < high:
        middle = (low + high + 1) // 2
        if _fits_at(
            spec,
            step,
            target,
            corpus,
            middle,
            policy,
            every_chunk=False,
            instruction_envelope=instruction_envelope,
            resolve_payload=resolve_payload,
        ):
            low = middle
        else:
            high = middle - 1
    size = low
    # Verify every chunk of every row; step down if snapping or escaping made a
    # non-longest chunk heavier.
    while size >= minimum:
        if _fits_at(
            spec,
            step,
            target,
            corpus,
            size,
            policy,
            every_chunk=True,
            instruction_envelope=instruction_envelope,
            resolve_payload=resolve_payload,
        ):
            return size
        size = int(size * 0.95)
    return None


@dataclass
class ChunkFit:
    """Admission inputs a chunk-fit run passes into recipe construction."""

    targets: dict  # model -> pinned live target
    policy: str
    rows: list = field(default_factory=list)
    _sizes: dict = field(default_factory=dict)
    # The run's frozen request rendering, so fit measures the bytes it will send.
    instruction_envelope: str | None = None
    resolve_payload: PayloadResolver = field(kw_only=True, repr=False, compare=False)

    def target(self, model):
        return self.targets.get(model)

    def size_for(self, spec, step):
        key = (step.model, step.op, repr(sorted(step.config.items())), step.instruction_mode)
        if key not in self._sizes:
            target = self.target(step.model)
            self._sizes[key] = (
                None
                if target is None
                else chunk_size(
                    spec,
                    step,
                    target,
                    self.rows,
                    policy=self.policy,
                    instruction_envelope=self.instruction_envelope,
                    resolve_payload=self.resolve_payload,
                )
            )
        return self._sizes[key]

    def _applicable(self, spec, step):
        """A one-character chunk fits, or fails only for capacity reasons."""
        target = self.target(step.model)
        corpus = _Corpus(step, self.rows)
        if target is None or not corpus.rows:
            return True
        row, text, _ = corpus.rows[0]
        try:
            result = _chunk_request_fits(
                spec,
                step,
                target,
                row,
                text[:1] or " ",
                self.policy,
                self.instruction_envelope,
                self.resolve_payload,
            )
        except ValueError:
            return False
        return result.fits or result.reason in CAPACITY_REASONS

    def admissible_primitives(self, spec, primitives):
        """Native models whose minimal chunk request cannot fit are left out.

        Any direct request is at least as large as a minimal chunk request, so a
        model that cannot take a ``CHUNK_MINIMUM`` chunk (for example a call
        ``max_tokens`` that reserves its whole window) cannot run any step.
        """
        from .recipes import chunk_sources

        if len(spec.calls) != 1 or not chunk_sources(spec):
            return primitives
        kept = []
        for primitive in primitives:
            applicable, fits = 0, False
            for step, _ in _templates(spec, [primitive]):
                if not self._applicable(spec, step):
                    # The contract cannot be expressed by this template (e.g. a
                    # records chunk over a span-list schema). That is not evidence
                    # about context fit, so it must not exclude the model.
                    continue
                applicable += 1
                fits = fits or self.size_for(spec, step) is not None
            if not applicable or fits:
                kept.append(primitive)
        return kept


def _templates(spec, primitives, models=()):
    """(chunked step, generator args) per model and operation, legacy plan order."""
    from .recipes import chunk_plans

    found = []
    groups = []
    for primitive in primitives:
        if primitive["kind"] == "choice":
            groups.append(("choice", {**primitive}))
    for mode in ("spans", "records"):
        for primitive in primitives:
            if primitive["kind"] == "extract" and mode in primitive.get("modes", []):
                groups.append((mode, {**primitive, "modes": [mode]}))
    for kind, primitive in groups:
        plans = chunk_plans(spec, [], [primitive], CHUNK_CEILING)
        step = next((s for p in plans for s in p.steps if s.over), None)
        if step is not None:
            found.append((step, ("primitive", kind, primitive)))
    if models:
        plans = chunk_plans(spec, [models[0]], [], CHUNK_CEILING)
        step = next((s for p in plans for s in p.steps if s.over and s.op == "llm"), None)
        if step is not None:
            found.append((step, ("model", "llm", models[0])))
    return found


def fitted_chunked_recipes(spec, models, primitives, fit, *, null_policy=False):
    """Per-model chunked programs whose every chunk request passes admission."""
    from .recipes import chunk_plans

    if len(spec.calls) != 1:
        return []
    plans = []
    for step, (owner, _kind, item) in _templates(spec, primitives, models):
        size = fit.size_for(spec, step)
        if size is None:
            continue
        corpus = _Corpus(step, fit.rows, "utf8-v2" if fit.policy == "context_measured_v3" else None)
        longest = corpus.longest()
        if longest <= size:
            continue  # One chunk would be the whole input: a direct step suffices.
        if any(
            len(_chunks(text, size, pieces, corpus.token_boundary)) > MAX_CHUNKS
            for _, text, pieces in corpus.rows
        ):
            continue  # The executor refuses more than max_chunks chunks.
        if owner == "primitive":
            plans.extend(chunk_plans(spec, [], [item], size, null_policy=null_policy))
        else:
            plans.extend(chunk_plans(spec, [item], [], size, null_policy=null_policy))
    return plans
