# Changelog

## 0.1.0.dev2 — unreleased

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
