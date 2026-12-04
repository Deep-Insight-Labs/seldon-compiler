# Changelog

## 0.1.0.dev3 — production-readiness candidate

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
