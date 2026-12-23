# Releasing

This guide is for maintainers.

## Publishing a release

1. Update the version in `pyproject.toml` and add a `CHANGELOG.md` entry. If the
   runtime pin changes, update the `seldon-runtime==` dependency to an already
   published runtime version.
2. Merge to `main` through a pull request with passing CI.
3. Tag the merged commit as `compiler-v<version>` and push the tag.

The tag runs `.github/workflows/compiler-publish.yml`. The workflow:

- refuses a tag that differs from the `pyproject.toml` version or isn't on `main`;
- runs Compiler CI;
- publishes the tested wheel and sdist to TestPyPI;
- installs that exact wheel with its dependencies from PyPI;
- publishes the same files to PyPI;
- attaches them, with the SBOM and provenance, to a GitHub release.

Uploads use trusted publishers bound to the `testpypi` and `pypi` environments; no
registry token is stored. Published versions are immutable, so a mistake needs a new
version.

## Build inventory and provenance

CI keeps the tested wheel and source archives, `sbom.cdx.json` and `provenance.json`
as an artifact named for the exact source commit.

- CycloneDX inventories a fresh environment containing the installed compiler with
  its `search` extra and its installer, excluding build and test tooling.
- The inventory includes transitive package identities and available license texts.
- Local file-install references are removed. Package identities, dependency edges,
  licenses and artifact hashes remain intact.

To reproduce the metadata locally:

1. Install the built wheel with its `search` extra into a fresh virtual environment.
2. Install `cyclonedx-bom==9.0.0` in a separate tooling environment.
3. Run:

```sh
cyclonedx-py environment /path/to/fresh/environment/bin/python \
  --pyproject pyproject.toml --mc-type library --short-PURLs \
  --gather-license-texts --output-reproducible --output-format JSON \
  --output-file dist/sbom.cdx.json
python scripts/release_metadata.py --dist dist --revision <exact-public-commit-sha> \
  --require-on-main
```

`--require-on-main` refuses a commit that isn't on `main`, so fetch `origin/main`
first. CI omits the flag because it also builds pull requests.

Provenance records:

- the compiler version;
- the exact runtime dependency pin;
- the public source revision;
- SHA-256 hashes of the archives and the SBOM.

It is **unsigned build evidence**. It does not authenticate the publisher and is not
a signed supply-chain attestation. See
[CycloneDX's CLI documentation](https://cyclonedx-bom-tool.readthedocs.io/en/latest/usage.html).
