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

`models.json` is a `compiler-models-v1` LocalConfiguration with explicit models
and operator-controlled network policy. Credentials use environment/file
references. No command accepts a literal API key. An unused model's unavailable
credential does not block validation; invoking that model still requires its key.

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

The initial local transport and exported artifacts support OpenAI-compatible chat
steps and supported deterministic runtime operators. Native `choice`/`extract`
steps and generated Python kernels cannot currently be exported; unsupported
transport/export capabilities fail explicitly. They do not silently become a
different algorithm or a hosted request.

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
python scripts/release_metadata.py --dist dist --revision <exact-public-commit-sha>
```

Provenance records the compiler version, exact runtime dependency pin, public
source revision, and SHA-256 hashes of the archives and SBOM. It is **unsigned
build evidence**, not a publisher authentication or a signed supply-chain
attestation. See [CycloneDX's CLI documentation](https://cyclonedx-bom-tool.readthedocs.io/en/latest/usage.html).
