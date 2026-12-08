# Changelog

## Unreleased — native-kernels-v1 (experiment branch)
- Pin `seldon-runtime==0.1.1.dev6` (local experiment build, not published).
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
- Fix: local native primitives now carry `qualified_pin` (the configured model
  revision). Without it, every local run with a native candidate and a
  construction role failed with `KeyError` while building the proposal payload,
  after paying for dataset generation. Found by the Phase B experiment.
- Fix: chunk-fit admission no longer drops a native model because of a chunk
  template the task's schema cannot express. A records template over a span-list
  schema raised `invalid_array_index` and was counted as "does not fit", which
  removed GLiNER from every local span task's search space.
- Fix: a program's 55 s deadline now starts when it holds a concurrency slot.
  Measurements launch every row at once; rows queued behind the concurrency limit
  used to burn their deadline waiting, time out with a sibling call in flight and
  stop the run on an unresolved attempt. Seen on every local confirmation run.
- Fix: a native request the candidate cannot express (`request_invalid` or
  `token_limit` before dispatch, e.g. empty text or a records chunk over a span
  schema) is now a failure of that candidate row with fallback, as in hosted
  serving. It previously propagated as a terminal error and stopped the run.
- Fix: under the cost (or latency) objective, measured quality now breaks ties
  before latency and the digest. Two GLiNER programs with equal cost were ranked
  by hash, so the one with span F1 0.97 beat the one with 1.0. This changes
  selection for new and resumed runs alike; a release should freeze it behind a
  new selection-contract version.
- Add opt-in local failure policies in `network` (defaults unchanged and omitted
  from configuration identity): `received_error_policy: "fail_row"` completes a
  received non-200 as a failed receipt held at its full cost bound, so that row
  fails without a resend instead of stopping the run; `usage_overrun_policy:
  "record"` records a usage overrun's actual charge and continues under the same
  cost cap; `connect_retries` (0-3) retries only connections that never reached
  the provider. Shared gateways return intermittent 502s and small token
  overruns that otherwise stop every long local compilation.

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
