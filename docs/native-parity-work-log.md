# Standalone native candidate parity — 2026-12-04

Scope: enable the existing shared native extraction/classification recipes through
standalone model configuration, bounded HTTP execution and runtime artifact export.
The hosted service, SDK, hosted artifact exporter and production flags are unchanged.

## Contract and integration boundaries

- `LocalModel` declares `fastino_gliner` or `system_one`, native modes, answer types,
  upstream identity/revision, network policy and optional prices. Native adapters
  are candidates; reference, generation, construction, reflection and judge roles
  remain chat requests. Capability declarations do not prove task quality.
- The existing recipes receive native descriptors; chat substitution/proposal model
  lists exclude native adapters. Native artifacts carry the same frozen capabilities.
- The actual transport remains asynchronous. Tests replace external providers with
  loopback HTTP servers, retaining real CLI subprocesses, SQLite admission/receipts,
  candidate execution, scoring, selection and explicit artifact export.
- Runtime bindings receive normalized native operation payloads and return decoded
  outputs. Runtime-only probes use the shared native wire/normalization helpers and
  loopback HTTP. No compiler, SDK or hosted control plane is needed at inference.
- Unknown usage retains uncertainty; retries/resume must not erase paid exposure.
  Native wire formats omit LLM output settings, while local accounting still
  reserves the configured output bound. Endpoint/credentials stay outside artifacts.

## Delivery

Compiler source version becomes `0.1.0.dev2`, depending on runtime `0.1.1.dev3`.
Both are unreleased source revisions until separately published. Install/build the
paired local runtime first. Do not update the hosted release pin to an unpublished
package. The runtime now owns portable System One wire helpers copied from the
existing hosted leaf; migrate that legacy leaf to a compatibility import when the
hosted runtime pin advances. GLiNER helpers are already shared.

## Validation evidence

Environment: macOS ARM64, Python 3.12.13, isolated virtual environments under
`/tmp/seldon-native-parity-{compiler,runtime}`. The compiler environment installed
normal search/test dependencies and built wheels; the runtime-only environment
installed only the runtime wheel and its dependencies. No editable installations.
Compiler baseline: `b1793d22d143a8baae5cad22a1b29f7501e477c3`.
Paired runtime commit: `49242d2`, based on `48914bbd67e516753a456e0a17a14664743e60b7`.

- Compiler complete installed suite: **367 passed** in 101.41 seconds. Tests and
  scripts were copied outside the checkout; `python -I -m pytest tests -q` executed
  the installed package. A subsequently added paid-native-failure regression passed
  separately. Total covered test cases: **368**.
- Final built-wheel native/provider/preparation lane: **31 passed** in 20.61 seconds,
  including that regression. Real CLI subprocesses compile both native task kinds,
  resume without dispatch, select a measured eligible native candidate, export it
  and execute two nonconstant inputs in a fresh runtime-only subprocess. The
  external model is a loopback HTTP fixture; scoring, accounting and lifecycle
  remain real. `SELDON_TEST_RUNTIME_PYTHON` selects the independent consumer.
- Runtime complete suite against the final installed wheel:
  `python -I -m pytest -q` → **230 passed, 3 deselected**. The existing default excludes
  slow/local-weight tests; no actual GLiNER weight inference is claimed.
- Wheel and source distributions built for both packages; `twine check` passed.
  Each repository's `scripts/verify_artifacts.py` passed fresh wheel and source
  installs. The compiler used its supported `--runtime-wheel` option because dev3
  is not published. This proves paired artifacts, not registry-only installability.
- Changed-file Ruff lint/format (100-column formatting), `git diff --check`,
  runtime schema regeneration check and compiler environment `uv pip check` passed.
- Portable System One helper AST matches the current hosted implementation,
  excluding only module documentation. Existing recipe golden tests pass.

Final wheel SHA256 values (builds retained locally under `/tmp/seldon-native-final`):

| Artifact | SHA256 |
| --- | --- |
| `seldon_compiler-0.1.0.dev2-py3-none-any.whl` | `fdf6c0e3f2538734b680e9d20ba838490b61eed98fb80b4142f8418af40a46a9` |
| `seldon_runtime-0.1.1.dev3-py3-none-any.whl` | `29fdc110b0c32b5a22f609193d2243088dd26b9e909eaf5fd08ea11a204cd782` |

Integration failures resolved during rehearsal: the CLI summary intentionally omits
plans, so selection assertions read the authoritative persisted result; shared
candidate construction normalizes plan versions before digest comparisons; native
stage payloads inherit response-format metadata but do not require a chat adapter's
structured-output capability. Runtime regression covers that latter boundary.

No paid-provider calls, publication or production changes occurred. Deterministic
provider tests prove integration and frozen wire behavior, not real model quality,
latency, savings or universal hosted/standalone outcome equivalence. Publish runtime
dev3 before compiler dev2. Hosted dependency-pin advancement and independent hosted
export remain separate work; current hosted installs are unchanged.
