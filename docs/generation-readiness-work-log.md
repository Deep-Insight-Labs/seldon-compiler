# Generation readiness review and repair

## Cause and contract

The enterprise demo exposed a production mismatch: a quote generated two small
examples, while execution requested five or ten examples per batch and required
every batch to reproduce the longest training-input length. One real training
string was 102,073 characters (25,912 assumed-vocabulary tokens before JSON
framing) against an 8,192-token generation allowance. Shortening the source's
sample input did not change that maximum. Longer transport timeouts would not fix
the output-fit mismatch.

The initial `dataset-v6` release uses `generation-plan-v1`. The shared planner selects the median
serialized-token-size training exemplar (lower median; digest tie-break), keeps
the original Function/evaluation data unchanged, and fits a batch of at most five
structured or ten simple inputs into 75% of the selected output allowance. The
remaining 25% covers output variation/framing beyond the already-counted JSON
envelope. The assumed tokenizer is an estimate, not a guarantee of model output.
One oversized exemplar fails before dispatch. Quote and execution render the same
request envelope and pin the same output limit. Bounded recent-input hashes avoid
copying increasingly large earlier documents into later prompts; exact duplicate
and holdout exclusion remains local.

Explicit truncation halves the next independent batch size. Truncation at one row
stops; unknown sent attempts are never replayed. All attempts remain under existing
cumulative limits. Completed siblings are reported before a fatal error propagates;
the hosted durable transport retains their receipts. This does not claim a failed
dataset is complete or turn partial rows into a qualifying result.

Genuine long labeled inputs retain their assigned roles. Existing split-execution
eligibility stays enforced. No artificial text padding, held-out input transfer,
synthetic accuracy claim or change to task labels is introduced.

## Interfaces and rollout

`generate_native` accepts a frozen `generation_plan` for v6. Earlier version
requests keep their historical payloads and audits, verified by the existing
golden vectors. Hosted adapters store the plan in the quote and pass it through
the worker; standalone preparation uses the same planner and validates it before
generation. New local requests default to v6. Hosted producer defaults remain
unchanged in the reader release; enable new-run v6 creation only after compatible
router/control/evaluation readers are deployed. Older readers reject unknown
generation versions before dispatch. Existing quotes are not rewritten.

## Validation and limits

Focused tests cover the real long-input failure shape, unchanged original data,
budget-fit planning, tampered plans, received truncation, single-row failure,
fatal sent timeouts with successful siblings, and HTTP failure classification.
Real loopback HTTP plus SQLite tests cover v6 generation and repeated execution
without reissuing completed calls. Existing v2–v5 request/output golden vectors
remain unchanged. Hosted unit tests cover quote pricing using the actual planned
preview count and recording-only zero-generation accounting.

These checks use deterministic local providers. They do not establish live-model
quality, provider latency, deployment acceptance or demo results. Package artifact
and production lifecycle acceptance are recorded in the parent Seldon work log.


## Versioned group identity correction (dev5)

The first v6 sentiment qualification completed 56 generation calls successfully.
Their 560 rows contained 361 normalized input identities (357 after preview-input
exclusion), but 53 of 56 responses reused one group label for the entire batch.
The nonadaptive v1 path treated that label as one scenario. Exact retained-response
replay reproduces 49 accepted rows and `insufficient_evidence`, without reaching a
semantic audit. No timeout, malformed response, schema rejection or missing usage
caused this failure.

`generation-plan-v2` makes independent row identity explicit and assigns the
existing adaptive identity hash from seed/batch/row to generated rows. Input
identity deduplication, holdout exclusion and the two agreeing semantic audits
remain mandatory before partitioning. Supplied dataset groups are unchanged.
`generation-plan-v1` keeps its original bytes and grouping behavior, with a golden
fixture produced before the change. Unknown plan versions fail before dispatch.

The shared `build(..., version=...)` API allows reader-first hosted rollout. New
standalone default semantics include v2; historical serialized semantics omit the
new optional field, retain their request digest and select v1. Preparation stores
the full plan before generation and resumes that checkpoint rather than rebuilding
it against changed defaults. SQLite interruption tests cover both versions.

A compact fixture retains actual synthetic provider rows (without customer,
transport or account metadata). Tests prove same-group unrelated rows survive v2,
exact duplicates and held-out inputs remain excluded, and an injected known
paraphrase is removed only after two agreeing audit decisions. V1 reproduces its
historical insufficiency. Real HTTP/SQLite replay and existing v2–v5 goldens remain
covered.

Counterfactual replay of all retained responses under v2 accepted 347 rows after
56 recorded calls, then requested an unrecorded small replenishment batch because
the changed retained-row count alters later batch sizes. Replay stopped there:
no missing response or semantic audit was fabricated. This proves the original
loss mechanism; it does not establish live v2 generation quality or a completed
production dataset. No paid retry was performed during implementation.


Dev5 local artifact validation: built wheel and sdist, installed the wheel in a
separate validation environment, copied tests/scripts outside the checkout, and
ran `python -I -m pytest -q tests`: **411 passed in 74.33s**. The environment reused
installed third-party dependencies only; the compiler resolved from the candidate
wheel in its own site-packages, with no source path injection. Parent/backend
installation remained dev4. Earlier source-checkout full-suite invocation mixed
new pytest source with dev4 isolated CLI subprocesses and correctly hit old-reader
rejection; that invocation was stopped and replaced by this artifact test.


## Bounded singleton outlier replenishment (dev8)

The actual saved joint-workflow source and quoted v2 plan reproduced
`generation_input_too_large` offline at exactly 78 accepted rows, 88 generated
attempts and four failed batches. The plan used batch size 3 and an 8192-token
output allowance. The scripted provider boundary reproduced three initial truncated
batches followed by one truncated singleton. This was an output outlier, not
increasing request context: the planner already strips evaluator data and includes
only bounded prior-input identities. No paid calls were made.

V3 preserves v2 generation bytes and independent row identities, but permits
new independent singleton replacements when explicit durable evidence says the bad
answer was terminal, dispatched and settled. Local received errors and hosted
reconstructed durable errors use the same structural evidence check. Repeated
outliers can be replenished without discarding completed siblings; the existing
2x attempts, stagnation stop, audit limits and frozen transport resources bound
persistent failures. No request is retried under the old operation, and no resource
limit increases. Historical v1/v2 plans and omitted metadata retain their original
behavior.

Generic public fixtures reproduce the observed counters without publishing private
source or benchmark content. Real loopback HTTP, the actual local transport adapter
and SQLite cover charges for received truncated responses, successful siblings,
completion after one or repeated outliers, reopening the run and no additional HTTP
dispatches or accounting on replay. Historical v1/v2 plan/request fixtures and
versioned preparation checkpoints cover byte identity and resume. Hosted application
route/persistence/deployment evidence remains owned by the parent Seldon work log.

Validation before release: focused generation/contracts/preparation and real
HTTP/SQLite checks passed **59 tests**. Wheel and sdist were built without publishing;
the wheel was installed in a separate `/tmp` validation environment. Tests and
scripts were copied outside the checkout and `python -I -m pytest tests -q`
passed **443 tests in 80.02s**. The compiler resolved from that wheel's own
site-packages; only third-party dependencies were reused from the backend venv.
Neither the backend nor NeMo environment was modified. Ruff and diff whitespace
checks passed. These offline checks do not establish production deployment or
live-provider generation quality.

## Input contract admission (dev10)

The shared compiler now validates generated inputs with the runtime's declarative
input checks before workflow execution. The new optional frozen
`input_admission_policy="input-admission-v1"` changes admission only for new runs;
absent metadata retains historical generation behavior and serialized identity.
Schema/invariant failures and malformed individual rows discard only those rows.
Valid siblings continue to the existing semantic audit, and replacement requests
retain the original independent IDs, attempt limits, settlement and resource bounds.

Supplied input preflight runs before evaluator inference. It rejects inconsistent
data, missing groups, duplicate input identities and evaluation input/group overlap,
with zero-based row/check/reason/path diagnostics containing no input values.
Distinct related inputs may still share a group. Rejected generation counts survive
prepared checkpoints and are re-emitted on resume. Runtime dev5 owns the bounded
check grammar and serving enforcement; the compiler does not duplicate the invariant
implementations or add generated code. Check-bearing exports require dev5, while
existing exports without checks retain their explicit dev4 minimum reader.

Validation uses loopback HTTP providers and real local SQLite accounting, including
cached response replay, filtered invalid spans, identifier/total checks and absence
of paid-workflow dispatch for invalid inputs. It does not establish live-provider
generation quality or production deployment acceptance.

Dev10 validation: the final wheel was installed into a separate virtualenv with
the published PyPI runtime `0.1.1.dev5`. Module-location and file-byte assertions
verified the tested compiler came from that wheel's own site-packages. Tests and
scripts were copied outside the checkout; `python -I -m pytest -q tests` passed
**487 tests in 94.61 seconds**, including real loopback HTTP/SQLite generation
replay, prepared rejection-counter resume, the installed CLI rejection path and
checked-artifact rejection before any provider dispatch. The validation environment
reused third-party dependencies only. An initial environment-location check found
same-version packages via the shared dependency directory; that unqualified test
invocation was interrupted, and both wheels were explicitly installed locally
before the final run.

Both wheel and source distributions independently passed `scripts/verify_artifacts.py`
in fresh environments, resolving runtime dev5 from official PyPI without a local
runtime override. Existing request/audit goldens, the strict historical paths and
new frozen-marker identity checks passed. Changed-file Ruff lint, 100-column format
checks and `git diff --check` passed. No paid provider calls or production mutation
were made. Publication and hosted reader deployment remain separate parent-owned
steps.

### Complete producer preflight and durable admission evidence

A follow-up boundary review found two ways invalid supplied inputs could still
incur setup costs: a group-atomic dataset could have insufficient partition
capacity before rubric inference, and labeled examples were outside the runtime's
sample-input constructor check. Under the new admission policy, preparation now
validates all labeled inputs locally and preflights known supplied-data layouts
before inference. The same pure layout calculation remains in the post-inference
check. Unknown inferred layouts can still incur evaluator-inference cost before
their layout is known; they cannot reach workflow execution without partitioning.

Evaluator inference under the new policy receives the authored task without
labeled examples. The original examples, expected values and assigned roles are
retained unchanged locally. Historical omitted-policy request payloads retain
their previous bytes. Sentinel request-capture tests cover both pending task
inference and rubric inference; invalid later training and confirmation inputs
fail before any callback is invoked.

Admission summaries now survive preparation/resume and reach final comparison
reports. They distinguish generated row-attempt slots, supplied rows, rejected
rows and retained audited inputs; semantic audit/deduplication can make those
counts nonadditive. Summary validation enforces content-free reason keys and
source/count consistency. Exports preserve the runtime manifest schema and add
an optional `compiler-input-evidence-v1` sidecar containing only the candidate ID
and admission summary. Historical exports without summary evidence retain their
single manifest file.

Follow-up validation used the candidate wheel installed alongside the published
PyPI runtime dev5 in the same isolated proof environment, with source-byte and
site-package location assertions. Copied-out tests and scripts passed
`python -I -m pytest -q tests`: **499 passed in 87.21 seconds**. Focused tests
cover partition capacity/group atomicity before inference, invalid labeled inputs
before inference, inference request privacy, summary checkpoint/resume/reporting
and the independent export sidecar. Fresh wheel and sdist installation probes both
passed. Changed-file Ruff, 100-column formatting and whitespace checks passed.
Only deterministic local/loopback providers were used; no live-provider or
production-readiness claim follows from these checks.
