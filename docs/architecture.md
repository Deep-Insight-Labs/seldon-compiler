# Architecture

This guide is for contributors. It maps the modules to the stages described in
[How compilation works](how-it-works.md), lists the extension points and states the
invariants that changes must preserve.

## Two packages

- **`seldon_compiler`** (this repository) decides *what* to run. It owns data
  preparation, search, scoring, selection, local accounting and export.
- **`seldon_runtime`** ([separate repository](https://github.com/Deep-Insight-Labs/seldon-runtime))
  decides *how* a plan executes. It owns plan and specification contracts, the
  interpreter, deterministic operators, native model wire formats and the artifact
  reader.

The compiler depends on one exact runtime version, so a plan is measured by the same
interpreter that later serves it. New deterministic operators belong in the runtime.

## Module map

| Stage | Modules |
| --- | --- |
| Contracts and frozen behavior | `compile_contract.py`, `frozen_options.py`, `contracts.py` (re-exports runtime contracts), `run_files.py` |
| Orchestration | `compile.py`, `native_search.py`, `round_execution.py` |
| Preparation | `preparation.py`, `input_admission.py`, `evaluator_inference.py`, `datasets.py`, `qualification.py`, `task_proof.py` |
| Input generation | `generation.py`, `generation_planning.py`, `generation_audit.py`, `simple_dataset.py` |
| Candidate space | `search.py` (`candidates`), `recipes.py`, `construction.py`, `context_fit.py`, `components.py`, `proposals.py`, `strict_schema.py` |
| Scheduling | `planning.py`, `search.py` (`next_candidate`) |
| Execution and measurement | `local_execution.py`, `measurement.py`, `execution_assessment.py` |
| Scoring | `assessment.py`, `evaluation.py`, `evaluators.py`, `task_metrics.py`, `judge_controls.py` |
| Improvement | `feedback*.py`, `constraint_feedback.py`, `refinement.py`, `conditional_candidates.py`, `conditional_gates.py`, `conditional_qualification.py`, `feature_catalog.py` |
| Selection and report | `selection.py`, `report_finalization.py`, `report_metrics.py`, `gap_selection.py` (opt-in research) |
| Local I/O | `local_provider.py`, `local_transport.py`, `local_state.py`, `local_models.py`, `cli.py`, `cli_messages.py`, `artifact_export.py` |

Some modules are shared with the hosted Seldon service, which runs the same compiler
behind its own scheduling and storage. That is why several modules accept storage,
transport and progress through parameters instead of owning them.

## Extension points

**Provider adapters.** `compile()` accepts any provider object with `models`, `network`
and an async `invoke(model_id, payload, *, role, operation_id)` that returns a
`ProviderResponse`. `LocalTransport` wraps it and owns admission, receipts and replay.
An adapter must enforce its own endpoint and credential rules on every request. It
must not change its model or network metadata after construction; doing so fails
with `provider_configuration_changed`. This is the seam for custom credential
storage or remote workers.

**Recipes.** Typed plans in `recipes.py` (`predefined`) and `construction.py` become
candidates. A recipe must pass the runtime's `validate_program` and must not
special-case task names. `search.py` interleaves recipes by topology.

**Evaluators and metrics.** Comparators live in `evaluators.py`, and check kinds in the
runtime's `EvaluationCheck`. Task metrics are in `task_metrics.py` (`METRICS`, plus
per-row statistics and `metrics_from_stats`). Changing statistical constants changes
selection behavior, so it needs a new behavior version (see below).

**Operators.** Deterministic operators are implemented in the runtime
(`seldon_runtime/semantic.py`, `executor.py`) and registered for planning in
`components.py`.

## Using the library

```python
from pathlib import Path

from seldon_compiler.compile import compile
from seldon_compiler.compile_contract import CompileRequest, LocalConfiguration
from seldon_compiler.local_provider import LocalProvider
from seldon_compiler.local_state import LocalRunStore
from seldon_compiler.run_files import read_json, run_identity


async def optimize():
    request = CompileRequest.model_validate(read_json(Path("request.json")))
    config = LocalConfiguration.model_validate(read_json(Path("models.json")))
    async with LocalRunStore(
        Path("run"), identity=run_identity(request, config), limits=request.limits
    ) as state:
        return await compile(
            request,
            provider=LocalProvider(list(config.models), config.network),
            state_store=state,
        )
```

Pass `on_event=` to receive the same progress events the CLI prints.

## Behavior versions

Every behavior that affects what is sent, measured or selected is named by a version
field in `FrozenSemantics` (`compile_contract.py`) or `frozen_options.py`. It is part
of the request digest and run identity. This gives three guarantees:

- `resume` replays the same operation identities and payloads;
- a run started with an older compiler keeps its behavior after an upgrade;
- saved requests keep their exact bytes and digests. Absent optional markers are
  left out of serialization.

To change a behavior, add a new version value and keep the old one working. Make the
new value the default for new requests only when it is ready. Don't edit what an
existing version does. Tests with frozen fixtures (`tests/fixtures`, `*_goldens.json`)
guard this; a change to a golden file needs a stated reason.

## Invariants

- **Held-out data stays held out.** Held-out inputs and labels never reach
  generation, proposal, reflection, judge calibration or routing-rule fitting.
  Evaluation examples never become dataset rows.
- **Every paid call has a durable identity.** Calls follow reserve → mark sent →
  complete, with a deterministic operation ID. A sent call without a receipt is never
  resent.
- **Decisions are saved before spending.** Checkpoints are first-writer-wins, so a
  resumed run makes the same decisions.
- **Unknown cost stays unknown.** It is never recorded as zero. Cost covers every
  attempt, including failures. Fallback answers never count as a candidate's quality.
- **No generated code.** Model proposals are validated into typed plans. The original
  output schema, instructions and reference-program calls are preserved.
- **No credentials in run data.** `run_files.assert_no_secrets` checks everything
  written or exported against configured key values.
- **No private platform imports.** `tests/test_package_boundary.py` and the
  installed-wheel probe enforce this.

## Tests

```sh
python -m pip install -e '.[search,test]' build ruff
python -m ruff check . && python -m ruff format --check .
python -m pytest tests
```

Tests run real local HTTP servers, SQLite state, CLI subprocesses and the runtime.
They never call a paid provider. CI installs the built wheel and runs the suite
outside the source checkout, so a test must not depend on repository-relative
imports beyond `tests/`, `scripts/` and `examples/`.
