# Contributing to Seldon Compiler

Thanks for helping. Bug reports, compatibility reports, documentation fixes, examples
and code are all welcome.

## Ways to help

- **Report a bug.** Open an issue with the command, the exit code, the JSON error
  (`error`, `message` and `correlation_id`), and the compiler and runtime versions
  (`pip show seldon-compiler seldon-runtime`). Use synthetic data. Never attach a run
  directory, real prompts or keys.
- **Report provider compatibility.** Tell us which OpenAI-compatible server or model
  worked or failed with the compiler, and with which model-file settings. This helps
  other users more than almost anything else.
- **Improve the docs or examples.** If something in the README or `docs/` confused you,
  a pull request that fixes it is welcome.
- **Add a recipe, metric or check.** Open an issue first to discuss the design. These
  change what the compiler measures or selects, so they usually need a new behavior
  version (see below).

Report security issues privately, following [SECURITY.md](SECURITY.md), not in a
public issue.

## Development setup

You need Python 3.12 on Linux or macOS.

```sh
git clone https://github.com/Deep-Insight-Labs/seldon-compiler
cd seldon-compiler
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install -e '.[search,test]' build ruff
python -m pytest tests
python -m ruff check . && python -m ruff format --check .
```

Tests use local HTTP servers, SQLite and CLI subprocesses. They never call a paid
provider, and new tests must not either. `examples/offline_demo.py` is a quick
end-to-end check that needs no API key.

The compiler depends on an exact `seldon-runtime` version. If your change needs a new
runtime operator or contract, it starts in the
[runtime repository](https://github.com/Deep-Insight-Labs/seldon-runtime) and lands
there first.

## How the code is organized

Read [docs/architecture.md](docs/architecture.md) before a non-trivial change. It maps
modules to stages, lists the extension points and states the invariants a change must
keep. The most important invariants:

- Held-out data never reaches a model that proposes or calibrates anything.
- A request that was sent but never answered is never resent.
- Unknown cost stays unknown, never zero.
- Models never produce executable code; proposals become typed plans.
- Credentials never enter run files or exports.

### Behavior versions

A saved request names the version of each behavior it uses, so resumed and repeated
runs behave identically. If your change alters what is sent to a model, how outputs
are scored or how candidates are selected:

1. Add a new version value next to the existing ones (`compile_contract.py` or
   `frozen_options.py`).
2. Keep the existing versions working unchanged. The golden fixtures in `tests/` check
   this.
3. Make the new behavior the default for new requests only when it has been reviewed.

Bug fixes that don't change any of those decisions don't need a new version.

## Pull requests

- Keep each pull request to one change, and explain why it is needed. For a bug fix,
  name the root cause.
- Add or update tests that fail without your change.
- Update the README or `docs/` when behavior or usage changes, and add an entry under
  `## Unreleased` in [CHANGELOG.md](CHANGELOG.md) for user-visible changes.
- CI must pass. It builds the wheel and runs the tests from the installed package,
  outside the source tree.
- Sign off each commit (`git commit -s`) to certify the
  [Developer Certificate of Origin](https://developercertificate.org/): you wrote the
  change or have the right to submit it under this project's license.

A maintainer will review your pull request. Larger changes are easier to review if
you open an issue first.

## License

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE), the project's license.

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
