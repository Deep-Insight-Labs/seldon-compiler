# Generation readiness review and repair

## Cause and contract

The enterprise demo exposed a production mismatch: a quote generated two small
examples, while execution requested five or ten examples per batch and required
every batch to reproduce the longest training-input length. One real training
string was 102,073 characters (25,912 assumed-vocabulary tokens before JSON
framing) against an 8,192-token generation allowance. Shortening the source's
sample input did not change that maximum. Longer transport timeouts would not fix
the output-fit mismatch.

`dataset-v6` uses `generation-plan-v1`. The shared planner selects the median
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
