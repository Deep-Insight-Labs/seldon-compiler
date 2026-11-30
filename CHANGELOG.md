# Changelog

## 0.1.0.dev1 — 2026-12-01

Preserve the supplied asynchronous provider adapter during compilation. Previously,
transport reconstructed a default HTTP provider and discarded custom custody or
worker-dispatch behavior. Freeze accounting metadata and reject adapter configuration
changes before admission/dispatch. Receipt replay continues without provider calls.
