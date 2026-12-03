# Seldon Compiler

Compile explicit LLM Functions into measured alternatives, select a candidate, and
export a data-only pipeline for the independent `seldon-runtime`. The compiler runs
locally against models and endpoints you configure. It needs no Seldon account,
gateway, database service, billing service, or cloud control plane.

This repository contains the optimizer, evaluation/search core, local runner and
CLI. The hosted Seldon platform, dashboard, enterprise authentication and production
infrastructure are separate products. This is **source-available software under
[Elastic License 2.0](LICENSE)**; it is not OSI open source. The license restricts
providing substantial functionality as a hosted or managed service. The independent
runtime retains its Apache-2.0 license. See [notices](THIRD_PARTY_NOTICES.md).

## Install and run

Use Python 3.12 on Linux or macOS with a local filesystem that supports POSIX file
locks. Start from a tagged checkout:

```sh
git clone https://github.com/Deep-Insight-Labs/seldon-compiler.git
cd seldon-compiler
git checkout compiler-v0.1.0.dev1
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[search]'
```

`python -m pip install .` installs the compiler and CLI. The `search` extra adds the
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
are available in the unreleased dev2 source with runtime dev3. Declare supported
native modes and answer types explicitly; only configured candidate models enter
search. Native models require an upstream identity and revision. Declare
capabilities, context/output limits, optional
revision and optional USD prices with provenance. Unknown prices remain unknown;
quality/latency objectives use finite call, output-token and time caps. Cost
objectives and monetary budgets require prices.

See [native model configuration](docs/cli.md#native-candidate-models) and the
[integration work log](docs/native-parity-work-log.md). The source versions must
be installed together until published: install the sibling runtime checkout with
`python -m pip install ../seldon-runtime`, then install this checkout with
`python -m pip install '.[search]'`. The tagged dev1 instructions above describe
the previous published version, which does not support native candidates.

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
