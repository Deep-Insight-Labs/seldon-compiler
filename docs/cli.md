# Local compiler commands

Install the package with its `search` extra. The `seldon-compiler` command and
`python -m seldon_compiler.cli` expose the same interface:

```sh
seldon-compiler validate --request request.json --config models.json
seldon-compiler compile --request request.json --config models.json --run-dir ./run
seldon-compiler resume --config models.json --run-dir ./run
seldon-compiler inspect --config models.json --run-dir ./run
seldon-compiler export --config models.json --run-dir ./run \
  --candidate <eligible-candidate-id> --output ./selected-artifact
```

`request.json` is a `compiler-request-v1` CompileRequest, including FunctionSpec,
role bindings, search preferences, dataset options and finite run limits.
Optionally pass `--examples examples.jsonl` to validate/compile/resume. Each
line must be an object such as `{"input":{"text":"a question"},"group":"case-1"}`;
these are the dataset input records, with optional group/family fields. Labeled
evaluation examples still belong in FunctionSpec.evaluation. JSONL has the same
8 MiB file limit and a 10,000-row limit; blank lines are rejected. Its parsed rows become dataset.inputs
before the request digest is frozen. Conflicting embedded dataset inputs are
rejected. Resume accepts only rows identical to the frozen request.

New standalone requests freeze `input_admission_policy="input-admission-v1"`.
`validate`, `compile` and `resume` check supplied inputs against the Function input
schema and optional `input_checks` before any provider call. Errors return
`provided_input_invalid` with `detail.row_index` (zero-based), `check_id`, `reason`
and declared `paths`; input values are omitted. For example:

```json
{"error":"provided_input_invalid","detail":{"row_index":2,"check_id":"source_spans","reason":"invalid_span_review_coordinates","paths":["input#/text","input#/spans"]}}
```

Declare input consistency beside the Function input schema, for example:

```json
{"input_checks":{"version":"input-checks-v1","checks":[
  {"id":"source_spans","kind":"spans","source":"input#/text","items":"input#/spans"},
  {"id":"candidate_ids","kind":"unique","items":"input#/candidates","key":"/id"}
]}}
```

The runtime also supports `foreign_key`, `compare`, `length` and `decimal_total`
checks, with optional input-only `when` predicates. Checks validate data and do not
normalize it. Generated invalid rows are counted by check/reason in progress;
valid siblings remain eligible and replacements use the frozen existing limits.
Historical serialized requests without the marker keep their original admission
behavior. Input checks themselves are enforced by the runtime before execution.
Compilation checks every labeled evaluation input locally before inference and
excludes labeled examples from the new-policy inference request. The original
examples and their assigned evaluation roles remain unchanged.
Compilation also checks supplied partition sizes and whole groups before evaluator
inference when the source already determines the layout. A layout that requires
evaluator inference can incur that inference cost; it is checked again before
workflow execution. Final comparison reports retain `input_admission` counts.
Exports optionally add `evidence.json` with the candidate ID and admission summary;
the independent runtime continues to consume the unchanged `manifest.json` schema.

`models.json` is a `compiler-models-v1` LocalConfiguration with explicit models
and operator-controlled network policy. Credentials use environment/file
references. No command accepts a literal API key. An unused model's unavailable
credential does not block validation; invoking that model still requires its key.

For chat endpoints that require `max_completion_tokens`, add
`"param_aliases": {"max_tokens": "max_completion_tokens"}` to that model's
configuration. This is the only supported alias and is rejected for native models.
Requests, output budgets and decoding keep the logical `max_tokens` contract; the
field changes only in the outgoing HTTP body. An omitted or empty mapping preserves
the existing request bytes and configuration identity. Changing the mapping changes
the frozen model configuration and requires a new compilation run.

Compile requires a fresh run directory. Resume uses its saved request; an optional
`--request` must have the same digest. The identity freezes the request, configured
model metadata and network policy. Credential references and values are excluded,
so rotating a key does not authorize different models or a larger budget. Config
is supplied again, not saved with the run. One SQLite writer owns execution;
inspection reads the last completed atomic report without changing accounting.

Run files are private: request and reports contain customer data. Directories use
0700 and JSON files 0600. Writes replace complete files atomically. Input and run
JSON must be bounded regular files; duplicate keys, nonfinite values, and symlinks
are rejected. Known configured credentials are checked before persistence and
export, including reflected JSON keys. This check is not a detector for arbitrary
personal information or secrets that the operator has not configured.

Standard output contains machine-readable status or safe errors. Progress is
written to standard error. Exit statuses are:

| Status | Meaning |
| --- | --- |
| 0 | Successful operation, including a valid comparison with no alternative |
| 2 | Invalid input, configuration, or candidate selection |
| 3 | Execution or dependency failure |
| 4 | Resource cutoff, incomplete evidence, or unresolved attempt |
| 130 | User cancellation |

Cancellation drains in-flight work and retains conservative exposure. A sent
attempt without a receipt is not retried automatically. Resume cannot reset limits
or clear unknown usage. A valid no-alternative report is useful evidence; it does
not become an exported optimized plan.

A received chat answer that is malformed, refuses the request, fails its schema,
or reports output truncation is stored as a failed-output receipt. Valid token
usage settles its actual cost even when the answer is unusable; absent usage
retains the conservative bound. Resume replays that same failure without another
send. A timeout without a response remains financially uncertain and is never
automatically resent. Provider HTTP statuses and sanitized transport causes are
diagnostics, not permission to reset an operation identity or spending limit.

Export requires an explicitly chosen eligible measured candidate. The resulting
single `manifest.json` is validated with the independently installed runtime
reader before exclusively claiming the fresh output directory. Its manifest is
written atomically. An I/O failure may leave that private directory for inspection;
a retry must choose a fresh destination and never overwrites it. It includes only
model capability requirements, never configured endpoints or credential references.
Bind those model identities to your own runtime transports when serving it.

By default, export removes evaluation examples and the exemplar `spec.inputs`.
If the frozen input schema requires an exemplar that cannot be removed while
retaining a valid FunctionSpec, export returns
`artifact_examples_require_opt_in`. Add **`--include-examples`** only if you intend
to include that exemplar and evaluation examples. Export never weakens your input
schema or invents replacement values. Required prompts, schema enums/constants,
and other execution contract text can themselves contain customer data and remain
part of the artifact. Full dataset rows and report payloads are never implicitly
exported. Hashes detect changes relative to the manifest; they do not authenticate
an untrusted compiler or artifact publisher.

The local transport and exported artifacts support OpenAI-compatible chat,
configured native `choice`/`extract` steps and supported deterministic runtime
operators. Native export requires runtime `0.1.1.dev3`. Generated Python kernels
remain unsupported; unsupported capabilities fail explicitly without becoming a
different algorithm or a hosted request.

## Native candidate models

In the unreleased compiler dev2/runtime dev3 pair, add native models to `models`
and their IDs to `roles.candidates`. Reference, generation, construction, reflection,
judge and evaluator roles still require chat models. For example:

```json
{
  "id": "pii-extractor",
  "upstream_model": "fastino/gliner2.5-multi-v1",
  "endpoint": "https://api.fastino.ai/v1/chat/completions",
  "protocol": "fastino_gliner",
  "capabilities": ["extract"],
  "native_modes": ["legacy", "spans", "records"],
  "revision": "operator-verified-deployment-revision",
  "context_length": 4096,
  "max_output_tokens": 4096,
  "auth_header": "X-API-Key",
  "credential": {"env": "FASTINO_API_KEY"}
}
```

Configure the actual endpoint's supported modes, revision and limits; the example
does not qualify an endpoint or establish task quality. `endpoint` is the complete
POST URL, not a base URL. Permit its origin in `network.allowed_origins`. Add known
prices with provenance for monetary budgets; missing prices/usage stay unknown.

For System One use `protocol: "system_one"`, `capabilities: ["choice"]`,
`native_modes: ["legacy", "pairs"]` and `native_answers` chosen from `choice`,
`boolean`, `noul`, `score`. `native_max_levels` bounds score levels. Optional
`native_profile.host` freezes `state_form` (`messages`, `json`, `text`),
`legend_format` (`object`, `array`) and `envelope` (`none`, `workers_ai`). Authentication
uses `Authorization` (Bearer), `X-API-Key` or `api-key` as configured. Profiles do
not override the complete configured endpoint or relax network policy.

The exporter records native capabilities and model identity, not endpoint/auth
configuration. Supply runtime bindings for every used native/chat model and any
reference fallback. `seldon_runtime.native_adapter.native_request` and
`normalize_native` provide the portable wire conversion; the caller still owns
HTTP, TLS, credential handling, timeouts and bounded responses. Same shared recipes
do not guarantee the same live result with different models or frozen semantics.

## Build inventory

Public CI retains the tested wheel/source archives, `sbom.cdx.json` and
`provenance.json` as an artifact named for the exact source commit. CycloneDX
inventories a fresh environment with the installed compiler's `search` extra and
its installer, excluding build and test tooling. It includes transitive package
identities and available license texts. Local file-install references are removed;
package identities, dependency edges, licenses and artifact hashes remain intact.

To reproduce the metadata locally, install the built wheel with its `search` extra
into a fresh virtual environment, install `cyclonedx-bom==9.0.0` in a separate
tooling environment, then run:

```sh
cyclonedx-py environment /path/to/fresh/environment/bin/python \
  --pyproject pyproject.toml --mc-type library --short-PURLs \
  --gather-license-texts --output-reproducible --output-format JSON \
  --output-file dist/sbom.cdx.json
python scripts/release_metadata.py --dist dist --revision <exact-public-commit-sha> \
  --require-on-main
```

A release revision must already be on `main`: published versions are immutable,
and `--require-on-main` refuses any other commit. Fetch `origin/main` first.
CI omits the flag because it also builds pull requests.

Pushing a `compiler-v<version>` tag runs `.github/workflows/compiler-publish.yml`.
It refuses a tag that differs from the `pyproject.toml` version or is not on `main`,
runs Compiler CI, publishes the tested wheel and sdist to TestPyPI, installs that
exact wheel with its dependencies from PyPI, then publishes the same files to PyPI
and attaches them with the SBOM and provenance to a GitHub release. Uploads use
trusted publishers bound to the `testpypi` and `pypi` environments; no registry
token is stored.

Provenance records the compiler version, exact runtime dependency pin, public
source revision, and SHA-256 hashes of the archives and SBOM. It is **unsigned
build evidence**, not a publisher authentication or a signed supply-chain
attestation. See [CycloneDX's CLI documentation](https://cyclonedx-bom-tool.readthedocs.io/en/latest/usage.html).
