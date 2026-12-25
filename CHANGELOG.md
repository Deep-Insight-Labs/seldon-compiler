# Changelog
## Unreleased
- Document the optimizer end to end. `docs/how-it-works.md` opens with a diagram
  (`docs/images/compile-run.svg`) and simplified pseudocode for a whole run and for
  the candidate scheduler, and the README's "How it works" shows the same diagram.
  The guide described confirmation before selection, which suggested held-out
  results pick the winner. In the code the shortlist is chosen from search and
  development results and frozen before any held-out input runs, so the sections
  are now ordered select, confirm, label. The routing step also states that a
  router must beat a mix of its two routes as well as each route alone. Behavior is
  unchanged.
- The README now opens with why the compiler exists: an LLM call with a fixed task
  description is a typed function, and a frontier model is only its first
  implementation. A new diagram (`docs/images/call-vs-program.svg`, with an opaque
  PNG render) contrasts one LLM call with a compiled program that mixes
  deterministic code, ML and decision models and a small LLM. It states the limits of the evidence, adds a results table for
  five workloads with their trade-offs and sources, and notes that those runs used
  the hosted service. "How it works" embeds `docs/images/compile-run-opaque.png`
  instead of the SVG. The README is also the PyPI project page, and a PNG displays
  in places that may not show an SVG. The opaque render stays readable on dark pages.
- The DCO check exempts bot accounts such as Dependabot, which sign off with a
  different email from their commit email.
## 0.1.0.dev15 — 2026-12-23
- `examples/models.openai.json` prices were checked against OpenAI's pricing page on
  2026-12-23 and now cite its current URL.
- Pull requests run a DCO check: every commit needs a `Signed-off-by` trailer
  matching its author (`git commit -s`), as `CONTRIBUTING.md` asks.
- `test_waiting_for_a_concurrency_slot_does_not_consume_the_program_deadline`
  failed intermittently in CI: each 0.6 s call had only 0.4 s of slack under a
  1.0 s deadline. It now runs 8 rows of 0.3 s under a 1.5 s deadline, so one call
  has 1.2 s of slack while the serial queue still overruns the deadline by 0.9 s.
  The test still fails if queue time counts against the deadline.
- Workflows reference every third-party action by full commit SHA, with the
  version as a trailing comment, instead of a movable tag or branch such as `@v4`
  or `@release/v1`. A moved or compromised tag can no longer change the code that
  runs in CI or publishes to PyPI. `.github/dependabot.yml` opens one grouped
  monthly pull request to update the pins.
- Lint and format are now enforced. The repository had no ruff configuration, so
  ruff applied its own default rules and reported 92 findings that CI never
  checked. `pyproject.toml` now selects the same rules as `seldon-python` (`E`,
  `F`, `I`, `UP`, `B`, line length 100), and a CI `lint` job runs `ruff check` and
  `ruff format --check` with ruff pinned to 0.17.6. Existing code is fixed to pass:
  import order, formatting, `itertools.pairwise`, an explicit `zip(strict=True)`
  where lengths always match, and loop values bound explicitly in closures that
  run within the same iteration. Behavior is unchanged.
- The `strict_schema` module docstring no longer cites an internal document
  that public readers cannot open. Behavior is unchanged.
- CLI errors now explain themselves. Every failure's `message` is a fixed
  explanation of its `error` code instead of one generic sentence. It still never
  contains run data.
  - Root cause: `_validate` turned every configuration error into
    `configuration_invalid`, so the specific code was lost.
  - Root cause: plain `ValueError` codes raised during preparation, such as
    `insufficient_evidence` and `unexpected_extra_groups`, fell through to
    `execution_failed` (exit 3).
  - Known codes are now reported as themselves: exit 2 for request and dataset
    problems, exit 4 for an evidence shortfall. Unknown exceptions stay opaque.
  - Provider HTTP failures that reach the CLI add `detail.upstream_status`.
  - `validate` now checks that supplied `--examples` exactly fill the data sets.
    Before, a wrong count passed `validate` and failed only after `compile` had
    created the run directory, so the retry needed a new `--run-dir`.
  - The `cancelled` and `unresolved_attempt` messages no longer suggest resuming.
    A run with an in-flight call at cancellation can't be resumed.
- Add `examples/offline_demo.py`. It runs compile, export and runtime execution
  against two fake local models, with no API key. CI runs it from the installed
  package; the CI test step now copies `examples/` beside `tests/` and `scripts/`.
- Add ready model files for OpenAI (`examples/models.openai.json`) and local
  OpenAI-compatible servers (`examples/models.local.json`). They replace the
  placeholder `examples/models.json`.
- Rewrite the README and `docs/` for new users:
  - explain each stage conceptually instead of by internal behavior-version names;
  - add a how-it-works guide, a report guide and a contributor architecture guide;
  - document how many supplied examples a run needs, every request field and the
    optional behaviors;
  - move release steps to `docs/releasing.md`;
  - move internal engineering work logs out of the public repository.
- Add `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, issue templates and a pull request
  template.
## 0.1.0.dev14 — 2026-12-21
### License changed to Apache-2.0
- The compiler is now open source under the Apache License 2.0, matching
  `seldon-runtime`. Elastic License 2.0 prohibited offering the compiler as a
  hosted or managed service, so it was not OSI open source and could not be
  embedded freely in other tools.
- Releases through `0.1.0.dev13` were published under Elastic License 2.0 and keep
  that license. The change applies from the next release onward.
- `LICENSE` holds the unmodified Apache-2.0 text, `NOTICE` records the change, and
  the package metadata declares `Apache-2.0`.
- Publish releases to PyPI. `compiler-publish.yml` runs on a `compiler-v<version>`
  tag that matches `pyproject.toml` and is on `main`. It reuses Compiler CI, uploads
  the tested wheel and sdist to TestPyPI, installs that exact wheel, then publishes
  the same files to PyPI through trusted publishing and attaches them with the SBOM
  and provenance to a GitHub release. Releases through `0.1.0.dev13` exist only as
  GitHub release assets.
### native-kernels-v1 and local compilation fixes
- Pin `seldon-runtime==0.1.1.dev6`.
- Add the optional frozen semantic `native_kernels: "native-kernels-v1"`. Unset
  requests keep their exact digest and recorded candidate list.
- With it, span recipes add two propagation twins of each native span program
  (grounded spans -> `propagate_spans` with `parts` false/true -> projection), and
  choice recipes add a described-option program whose option descriptions come
  from `label: definition` lines or JSON objects keyed by labels in the
  instructions; undefined labels keep their name.
- `propagate_spans` stays out of planner registries and the proposal plan schema,
  so frozen proposal and feedback payload bytes are unchanged.
- Export pins runtime dev6 only when the selected plan needs it.
- Fix: chunk-fit admission no longer drops a native model because of a chunk
  template the task's schema cannot express. A records template over a span-list
  schema raised `invalid_array_index` and was counted as "does not fit", which
  removed GLiNER from every local span task's search space.
- Fix: under the cost (or latency) objective, measured quality now breaks ties
  before latency and the digest. Two GLiNER programs with equal cost were ranked
  by hash, so the one with span F1 0.97 beat the one with 1.0.
  **Behavior change:** this is not versioned behind a new selection contract. It
  applies to new runs and to runs resumed after upgrading, so a resumed run can
  select a different candidate than it would have under dev13.
- Add opt-in local failure policies in `network` (defaults unchanged and omitted
  from configuration identity): `received_error_policy: "fail_row"` completes a
  received non-200 as a failed receipt held at its full cost bound, so that row
  fails without a resend instead of stopping the run; `usage_overrun_policy:
  "record"` records a usage overrun's actual charge and continues under the same
  cost cap; `connect_retries` (0-3) retries only connections that never reached
  the provider. Shared gateways return intermittent 502s and small token
  overruns that otherwise stop every long local compilation.
## 0.1.0.dev13 — dataset-v7 rows carry a group
- The `generation-plan-v4` request now asks for a distinct `group` on every row.
  Hosted preview admission rejects rows without one (`$dataset:group_required`):
  a live dataset-v7 study rejected all 20 preview rows and the run ended before
  generation. dataset-v7 still assigns its own row identities.
## 0.1.0.dev12 — dataset-v7 and local native compilation fixes
### dataset-v7: small synthetic datasets that complete
- New generation version `dataset-v7` with planner `generation-plan-v4`
  (`seldon_compiler.simple_dataset`). Root cause: the semantic duplicate audit in
  v4–v6 removed about half of every generated dataset (agreed pairs 162–576 for
  about 349 inputs), so a fixed 280-input target failed 17 of 20 live dataset-v6
  trials. v7 removes the audit and the fixed target: about 120 inputs (60 for long,
  nested or multi-call inputs), exact/normalized deduplication only, and splits
  that shrink in proportion. It fails only below one input per used split.
- Repetition is prevented at the source: every row carries a one-line scenario and
  later batches receive the earlier lines (at most 200 lines of 120 characters).
  The v4 plan sizes batches with that worst-case history.
- Invalid rows are counted and dropped without discarding their batch. Malformed
  answers, refusals and received transient errors are replaced within the 2x
  attempt ceiling; unknown dispatch and cancellation stay fatal.
- `dataset-v6` and earlier versions are unchanged; the standalone default stays v6.
### Local native compilation fixes
- Local native primitives now carry `qualified_pin` (the configured model
  revision). A local run with a native candidate and a construction role raised
  `KeyError` while building the proposal payload, after dataset generation had
  been paid for.
- A program's 55 s deadline now starts when it is admitted to one of
  `max_concurrency` execution slots. Measurement starts every row at once, so
  rows queued behind slower siblings timed out, cancelled their in-flight call and
  stopped the run on an unresolved attempt. Chunked programs can still queue
  their chunk calls inside the deadline.
- A native request refused before dispatch (`request_invalid` or `token_limit`,
  e.g. text beyond the encoder window) now fails that candidate row, as hosted
  serving does, instead of stopping the run. Nothing is sent or charged.
- Found by the native-kernel expansion experiment (seldon spike
  `native_kernel_expansion`); each fix has a regression test that fails without it.

## 0.1.0.dev11 — provably unsent deadline cutoffs are not measured

- New stable failure code `run_deadline_unsent` for work a pre-dispatch fence
  refused near the run deadline. It is in `report_metrics.NOT_MEASURED`, so such
  inputs leave the measured denominator. Before, these fences raised
  `run_lease_lost`, which reports count as unknown dispatch and therefore as
  measured non-passes (90 apparent candidate failures in one production run).
  `run_lease_lost` keeps its conservative meaning for post-execution fences.

- `scripts/release_metadata.py --require-on-main` refuses a release revision that
  `origin/main` does not contain; the release procedure in `docs/cli.md` uses it.
  Published versions are immutable, and `seldon-runtime` dev4/dev5 were
  published from a feature branch.
- Test that a sent timeout is accounted `unknown`, never `not_dispatched`.

## 0.1.0.dev10 — validate input consistency before execution

Schema-valid synthetic inputs could contain inconsistent span coordinates,
identifiers, references or totals and reach a paid workflow before failing. New
standalone runs freeze `input_admission_policy="input-admission-v1"` and use the
runtime's bounded input validator during generation. Invalid rows are excluded
individually while valid siblings remain eligible for the existing semantic audit.
Replenishment stays within the original generation and spending bounds. Rejection
counts use check IDs and reason codes and survive preparation checkpoint/resume.

Supplied inputs fail before evaluator inference or provider calls, with content-free
row/check/path diagnostics. Exact duplicate supplied inputs and overlap with
evaluation input/group identities are rejected; distinct related rows retain
shared-group partitioning. Missing policy metadata preserves historical semantics
and serialized request identities. The compiler requires runtime `0.1.1.dev5`;
exports declare dev5 only when input checks are present and retain dev4 otherwise.
Known supplied-data partitions are checked before rubric inference; unknown task
layouts are rechecked after inference and before workflow calls. Final reports and
checkpoints retain an `input_admission` count summary. Export writes an optional
content-free `evidence.json` sidecar without changing the runtime manifest schema.
All labeled evaluation inputs are checked locally before inference; their labels
and inputs are excluded from the new-policy inference request and retained locally.

## 0.1.0.dev9 — best-effort generated execution proofs

Labeled tasks previously failed preparation when bounded generation and semantic
audits retained fewer than the final-only execution-proof target, even though
independent labeled quality evidence was already available. Fresh standalone
requests now freeze `task_proof_policy="best-effort-v1"`. Only labeled final-only
generated proofs accept a nonempty audited subset on bounded exhaustion. All
new siblings pass the existing audits before they can be returned. Targets, actual
proof counts, shortfalls and stop reasons survive checkpoints and appear in
comparison reports separately from appended labeled confirmation examples. Small
proofs use the existing group-preserving partitioner without a five-family quota.

Generation attempts, budgets, audit decisions, input isolation, labeled examples
and quality requirements are unchanged. Zero evidence and fatal or uncertain
provider/audit failures remain failures; no padding or fabricated inputs are added.
Missing policy metadata preserves strict historical behavior and serialized
identity. Hosted adapters can freeze the shared policy after compatible readers
are deployed. Runtime remains `0.1.1.dev4`.

## 0.1.0.dev8 — bounded singleton generation replenishment

A received truncated singleton previously stopped dataset generation immediately,
even when other independently generated rows were valid. New standalone runs freeze
`generation-plan-v3`, which replenishes independent examples after terminal,
dispatched, fully settled singleton truncations. Completed siblings remain eligible.
Unknown accounting or dispatch never receives this allowance. Every replacement
uses a new operation identity within existing generation-attempt, stagnation,
output, time and spending limits. Persistent failures cannot create an unbounded
loop or release previous charges.

V3 preserves v2 request envelopes, compiler-owned row identities, deduplication,
semantic audits and quality requirements. Explicit v1/v2 plans retain their bytes
and immediate singleton-failure behavior; missing serialized metadata still selects
v1. Resume reuses the frozen plan and recorded responses without resending them.
The shared generator is used by both standalone and hosted adapters; hosted creation
can select v3 explicitly after its readers are deployed. Runtime remains dev4.

## 0.1.0.dev7 — preserve inherited conditional workflows during qualification

The compiler applied the new-routing comparator requirement to every v5 program,
including the customer's unchanged source graph and model-only replacements. Those
workflows need not be expressible as a new route between two unconditional models,
so valid direct alternatives were removed with `route_baselines_unidentified`.

Shared nomination now distinguishes inherited source control from new routing.
Model and instruction/schema tuning can preserve that control only when operations,
call bindings, inputs, configuration, predicates, edges, deterministic kernels and
limits remain identical. These alternatives retain normal task-quality, failure,
resource and selection requirements; prompt changes remain non-direct and do not
acquire a new conditional-gain claim. New routing still requires the existing
comparator/support qualification. Runtime remains `0.1.1.dev4`.

## 0.1.0.dev6 — declared reference workflows

- Preserve optional `spec.reference_program` through reference execution, all direct
  model-assignment candidates and standalone export. The runtime's central helper
  replaces separate bare-call constructors that lost deterministic final processing
  and conditional reference control flow.
- Compare direct alternatives against the reference graph, allowing only LLM-model
  and fallback changes. Existing deterministic reference kernels no longer count as
  optimizer structural gains or cause direct baselines to disappear from screening.
- Advertise span-review operators only in registry v7 and include the declared
  reference graph in new planner tasks; historical registry/schema prompts retain
  their bytes. Validate the optional frozen reference-registry marker.
- Require runtime dev4 for the new source contract; previous source serialization,
  digest and sequential behavior remain unchanged when the field is absent.

## 0.1.0.dev5 — independent generated-row identities

New standalone preparations freeze `generation-plan-v2`. Live provider responses
used a batch label as every row's group; treating that label as scenario identity
discarded unrelated valid inputs until generation exhausted its bound. V2 assigns
stable per-row identities and retains exact exclusion plus independent semantic
duplicate auditing before partitioning. Historical v1 plans retain their original
request bytes and grouping rules.

Freeze local generation plans before dispatch and reuse them on resume. An optional
serialized `generation_plan_version` identifies the new semantics; its absence
keeps old request digests unchanged and selects v1. Hosted consumers can select v1
explicitly while rolling out v2 readers, then enable v2 creation separately.

This fixes data preparation, not measured model quality. No relaxed audit, larger
attempt/spend limit or fabricated qualification result is introduced.

## 0.1.0.dev4 — explicit chat token-field compatibility

Caller-owned chat model configuration can declare
`param_aliases: {"max_tokens": "max_completion_tokens"}` for endpoints requiring
the latter field. This mirrors the hosted transport's existing mapping. Logical
output budgets and decoding stay unchanged; mapped HTTP size is checked before
dispatch. Empty/default mappings preserve existing identities and wire bytes;
native models and unsupported mappings are rejected.

This changes transport compatibility, not optimization policy or runtime artifact
requirements. Runtime remains `0.1.1.dev3`.

## 0.1.0.dev3 — 2026-12-04

New standalone runs freeze `dataset-v6`: a shared generation planner selects a
training-only representative and a batch that fits the model's output allowance.
Full source and evaluation inputs are preserved. Oversized representative requests
fail before generation, and explicit truncation reduces independent replacement
batch size. Historical generation contracts retain their request bytes.

Preserve successful generation siblings before reporting a fatal batch. Align
received-failure replacement with hosted behavior while never replaying uncertain
dispatches. Chat decoding now records known usage before validating the answer;
invalid outputs and refusals retain terminal receipts and replay without resend.
Sanitized error projection preserves sent/unsent evidence and timeout causes.

Hosted consumers must deploy compatible readers before creating v6 runs. Package
tests, deployment acceptance and paid-provider qualification are separate evidence.

## 0.1.0.dev2 — 2026-12-04

Standalone compilation now considers configured System One choice and Fastino
GLiNER extraction/classification candidates using the existing shared recipes.
Previously the local entrypoint supplied no native capabilities and excluded these
models from search. Native execution preserves bounded transport, usage accounting
and resume behavior. Reference and compiler-generation roles remain chat-only.

Selected native plans export to runtime `0.1.1.dev3` with explicit protocol, modes,
model identity and capability requirements. Runtime dev3 must be installed before
this compiler; older manifests remain readable by that runtime. Generated kernels
remain unsupported. No hosted deployment or package publication is implied.

## 0.1.0.dev1 — 2026-12-01

Preserve the supplied asynchronous provider adapter during compilation. Previously,
transport reconstructed a default HTTP provider and discarded custom custody or
worker-dispatch behavior. Freeze accounting metadata and reject adapter configuration
changes before admission/dispatch. Receipt replay continues without provider calls.
