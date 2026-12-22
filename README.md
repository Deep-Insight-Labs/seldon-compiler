# Seldon Compiler

Compile explicit LLM Functions into measured alternatives, select a candidate, and
export a data-only pipeline for the independent `seldon-runtime`. The compiler runs
locally against models and endpoints you configure. It needs no Seldon account,
gateway, database service, billing service, or cloud control plane.

This repository contains the optimizer, evaluation/search core, local runner and
CLI. The hosted Seldon platform, dashboard, enterprise authentication and production
infrastructure are separate products. The compiler is open source under the
[Apache License 2.0](LICENSE), the same license as the independent runtime.
Releases through `0.1.0.dev13` were published under
Elastic License 2.0 and keep that license. See [notices](THIRD_PARTY_NOTICES.md).

## Install and run

Use Python 3.12 on Linux or macOS with a local filesystem that supports POSIX file
locks. Install the published preview from PyPI:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'seldon-compiler[search]==0.1.0.dev14'
```

To work from source, clone the repository, check out `compiler-v0.1.0.dev14` and
run `python -m pip install '.[search]'`. Without the extra, the package installs
the compiler and CLI. The `search` extra adds the
existing SMAC scheduler and optional GEPA refinement. Without SMAC, the documented
search fallback applies; requesting GEPA requires its extra. Model weights are not
bundled. The pinned public runtime includes its tokenizer vocabulary, so token
budgeting needs no first-use tokenizer download.

Copy [the sample model configuration](examples/models.json), replace the endpoint
and upstream model IDs with your own, and set the referenced environment variable.
Use [the sample request](examples/request.json) as a starting point for an explicit
Function contract. The samples require a real configured model and can incur
provider charges; tests use local fixtures instead.

```sh
seldon-compiler validate --request examples/request.json --config models.json
seldon-compiler compile --request examples/request.json --config models.json --run-dir ./run
seldon-compiler inspect --config models.json --run-dir ./run
seldon-compiler resume --config models.json --run-dir ./run
seldon-compiler export --config models.json --run-dir ./run \
  --candidate <eligible-candidate-id> --output ./artifact
```

Compilation compares real executions; an eligible improvement is not guaranteed.
A comparison with no qualifying alternative is a valid result. Export requires an
explicit eligible candidate. The [CLI guide](docs/cli.md) documents files, exit
statuses, resume and example-data inclusion. There is no automatic deployment,
activation, alias registration, hosted telemetry or model-account fallback.

The library entrypoint is asynchronous:

```python
from seldon_compiler.compile import compile
from seldon_compiler.compile_contract import CompileRequest, LocalConfiguration
from seldon_compiler.local_provider import LocalProvider
from seldon_compiler.local_state import LocalRunStore
from seldon_compiler.run_files import read_json, run_identity
from pathlib import Path


async def optimize():
    request = CompileRequest.model_validate(read_json(Path("request.json")))
    config = LocalConfiguration.model_validate(read_json(Path("models.json")))
    async with LocalRunStore(
        Path("run"), identity=run_identity(request, config), limits=request.limits
    ) as state:
        return await compile(
            request, provider=LocalProvider(list(config.models), config.network), state_store=state
        )
```

## Models, budgets and privacy

Every invoked role is explicitly configured: reference/candidate, dataset
generation, construction, reflection, evaluator inference and semantic judge.
Unused roles can be omitted. OpenAI-compatible chat completions supports reference
and compiler roles. Native candidate protocols `system_one` and `fastino_gliner`
are supported with runtime dev3 or later; this source checkout requires dev5. Declare supported
native modes and answer types explicitly; only configured candidate models enter
search. Native models require an upstream identity and revision. Declare
capabilities, context/output limits, optional
revision and optional USD prices with provenance. Unknown prices remain unknown;
quality/latency objectives use finite call, output-token and time caps. Cost
objectives and monetary budgets require prices.

See [native model configuration](docs/cli.md#native-candidate-models) and the
[integration work log](docs/native-parity-work-log.md). The tagged compiler installs
its exact runtime dependency. Earlier dev1 does not support native candidates.

Keys are environment/file references, never command-line values or exported
credentials. HTTPS verifies certificates and hostnames; a private CA is supported.
Trusted configuration owns endpoint origins and private-network CIDRs. DNS and
socket checks block metadata/rebinding, redirects and ambient proxy bypass.
Explicit loopback HTTP exists for local tests; use TLS for private inference.

Local SQLite records every dispatched attempt and cumulative resource exposure.
Confirmation resources are protected from search. Completed receipts are replayed;
sent attempts without a receipt remain uncertain and are never automatically
reissued. Cancellation drains in-flight work. Resume cannot enlarge a run's limits
or reset spending, and replayed timings are not fresh latency samples. This is a
single-process local budget, not organization-wide distributed spend enforcement.

New standalone requests use `dataset-v6` synthetic generation. The compiler chooses
a representative training input, plans batches against the configured generator's
output allowance with 25% headroom, and freezes the request shape. New preparations
freeze `generation-plan-v3`: generated rows receive compiler-owned stable identities,
so a provider's batch-level group label cannot discard unrelated inputs. Received,
terminal and fully settled singleton truncations can be replaced by fresh independent
examples within existing attempt, stagnation and resource limits. Exact
input/holdout exclusion and independent semantic duplicate auditing still precede
partitioning. The complete plan is checkpointed before generation and reused on
resume. Historical serialized semantics without `generation_plan_version` retain
v1 identity and bytes; explicit semantics may select `generation-plan-v1`,
`generation-plan-v2` or `generation-plan-v3`. A representative that cannot fit
one output is rejected before calling the provider.

`dataset-v7` (with `generation-plan-v4`; each requires the other) is a smaller,
simpler alternative. It targets 60 training, 20 development and 40 final inputs,
or half that when inputs are long (over about 1,000 tokens), nested or feed a
multi-call workflow; `training_target` does not apply. Each generated row names its
situation in one line, and later batches receive the earlier lines so the model can
avoid repeats. Only malformed rows and exact or normalized duplicates are removed;
there is no semantic duplicate audit. Generation stops at the target, after two
answered waves add nothing new, or at twice the target in attempts. Splits then
shrink in proportion to the inputs produced, and preparation fails only when there
are fewer inputs than used splits. A paraphrase can occasionally fall on both sides
of a split; no step checks for that. Full source
and labeled inputs remain unchanged; long-input coverage comes from genuine
measurements, not generated padding. A smaller synthetic exemplar is not evidence
that long customer inputs were tested. Chunked alternatives still require an actual
split execution before export eligibility.

Received truncated answers consume their recorded usage and trigger smaller new
batches under the existing cumulative limits. V3 replenishes settled singleton
outliers within those same bounds. V1/v2 stop at the first singleton truncation.
A singleton without terminal settlement evidence never qualifies for replacement.
Fresh standalone requests also freeze `task_proof_policy="best-effort-v1"`. For
labeled tasks with only generated final execution proofs, 80 inputs (16 without
labeled confirmation) are a target. If the existing generation or audit limits
leave fewer inputs, the compiler uses the nonempty audited subset and records
`task_proof` with target, retained count, shortfall and stop reason in progress,
prepared checkpoints and comparison reports. Labeled training, development and
confirmation examples, isolation, paired semantic audits and quality gates remain
unchanged. A partial proof does not imply adequate task quality. No generated row
is padded to satisfy an input-length target. Empty evidence and fatal or uncertain
provider/audit failures still stop compilation. Resume restores the actual frozen
proof count without refilling it. Historical serialized requests without the
marker retain strict counts and their original identity. Other dataset layouts
and explicitly supplied input datasets retain their existing behavior.

Fresh standalone requests also freeze `input_admission_policy="input-admission-v1"`.
Generated inputs must satisfy the input schema and optional `spec.input_checks`
before they enter execution. Checks can verify source span offsets and text,
unique identifiers, references, counts, scalar comparisons, lengths and decimal
totals. They reject inconsistent data without rewriting it. Invalid generated
rows do not discard valid siblings; independent replacements use the existing
generation attempt and resource limits. Progress records rejected row counts by
check and reason, and preparation checkpoints retain those diagnostics on resume.

Supplied `dataset.inputs` and every labeled evaluation input are checked locally
before evaluator inference or provider calls. Evaluation labels remain unchanged,
and inference receives no labeled examples under the new policy.
An invalid row reports a zero-based row index, check ID, reason and declared paths,
without echoing its contents. Supplied inputs must have nonempty groups, must not
repeat identical inputs, and must remain separate from evaluation inputs/groups.
Distinct related rows may share a group. Historical requests without the input
admission marker keep their previous admission behavior. Input checks remain part
of the exported execution contract: artifacts with checks require runtime dev5;
artifacts without checks retain their dev4 minimum reader.
Known supplied-data layouts are partitioned before evaluator inference, including
whole-group assignment. If the task's layout must first be inferred, that inference
can incur cost; the resolved dataset is still checked before workflow execution.
The `input_admission` summary distinguishes supplied rows, generated attempt slots,
rejections and retained inputs in checkpoints and final comparison reports. Exports
include that content-free summary in an optional `evidence.json` sidecar, outside
the runtime manifest; historical exports without the summary keep one manifest file.

Sent requests without a response remain uncertain and are never replayed. Failed parallel generation reports its successful siblings before
stopping. Requests frozen with earlier dataset versions retain their original
payloads and audit rules; resume does not migrate a run to v6.

Run directories contain customer inputs and outputs: keep them private. Directories
use mode 0700 and files 0600. Export omits endpoints and credentials, and removes
examples by default where the frozen spec permits it. Prompts and schemas remain
customer data. See the CLI guide before sharing an artifact.

## Runtime handoff

The export's `manifest.json` contains the plan, spec, semantic versions, model
requirements and integrity hashes. Load it with `seldon_runtime.artifact.Artifact`,
bind its required model identities to your own async provider transports, and
execute with new inputs. The [runtime-only test example](tests/runtime_cli_probe.py)
shows the full handoff against a synthetic loopback endpoint. Use your own verified
TLS transport for real models. The runtime validates the artifact and capabilities
without importing the compiler. It does not start an HTTP server for you.

## Development and evidence

```sh
python -m pip install '.[search,test]' build
python -m pytest tests
python -m build
python scripts/verify_artifacts.py dist/*
```

Tests cover actual local HTTP/SQLite/runtime compilation, CLI subprocesses,
protected resources, interruption/replay, malformed providers, credential handling
and runtime export. External model providers are replaced by deterministic local
HTTP servers; these checks are not claims of model quality or paid-provider
qualification. The installed-wheel probe rejects private platform imports and
editable installs. Public CI runs from an installed distribution outside the
source checkout. See [security reporting](SECURITY.md).


## Provider adapters

`LocalTransport` preserves the supplied asynchronous provider's `invoke` method.
An adapter supplies validated `models` and `network` metadata and the same async
`invoke(model_id, payload, *, role, operation_id)` contract as `LocalProvider`.
It must enforce its endpoint and credential authority on every physical dispatch.
The compiler still owns durable admission, protected resources and receipt replay.
Changing adapter model/network metadata after transport construction fails before
provider dispatch; create a new compatible run/configuration instead. This seam
allows external custody and worker dispatch without copying keys into environment
variables or bypassing compiler accounting.

## Existing workflow control and output

A Function may declare optional `spec.reference_program`, using the runtime's
bounded data-only Plan format to describe deterministic processing and conditional
steps around its saved calls. Each original call appears once with its exact model,
ID and original request; branches may skip calls. Native/generated reference steps,
extra paid calls and altered instructions are rejected. The final value satisfies
`spec.output_schema` and is scored like any replacement.

Reference execution and explicit failure fallback use that complete program.
Direct model-substitution candidates retain its kernels, bindings and control flow;
only models and fallback allowance change. Such a substitution remains a direct
baseline in screening and reports. A changed kernel or route is a workflow change.
When the field is absent, existing sequential reference behavior and digests remain
unchanged. Artifacts with a declared reference workflow require runtime dev4, so
older readers reject them instead of losing their output/control semantics.

Existing conditional source workflows retain their baseline role during compilation.
Model/prompt tuning that preserves all source routing and deterministic processing
faces the usual quality, failure and resource checks, without claiming a newly
learned routing improvement. New predicates, edges, steps or kernel changes still
require conditional comparator qualification. Prompt-tuned variants remain separate
from direct model substitutions.

## Native-model kernels (experimental)

Set `"semantics": {"native_kernels": "native-kernels-v1"}` in a request to let
recipes add span propagation after native span extraction and described options
for native choice questions. It requires `seldon-runtime` 0.1.1.dev6. Without the
setting, request identities and candidate lists are unchanged.
