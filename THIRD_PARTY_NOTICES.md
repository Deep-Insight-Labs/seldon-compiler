# Third-party dependencies

The compiler calls separately installed libraries. Their licenses remain in force;
The Apache License 2.0 applies to this compiler's source, not to those libraries.
No third-party library source or model weights are vendored in this repository.

This table identifies direct dependencies, rather than claiming to be an exhaustive
inventory of every transitive package or binary selected by pip. The notices and
license files in the exact installed distributions are authoritative. Preserve
those files when assembling an offline wheelhouse, container, or redistribution.

| Distribution | Purpose | Upstream license / notice source |
| --- | --- | --- |
| seldon-runtime | Plan execution and token policy | [Apache-2.0 and bundled asset notices](https://github.com/Deep-Insight-Labs/seldon-runtime) |
| pydantic | Typed contracts | [MIT](https://github.com/pydantic/pydantic/blob/main/LICENSE) |
| jsonschema | JSON Schema validation | [MIT](https://github.com/python-jsonschema/jsonschema/blob/main/COPYING) |
| numpy | Numerical operations | [BSD-3-Clause; additional bundled component notices](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| scipy | Statistical operations | [BSD-3-Clause; binary distributions carry additional library notices](https://github.com/scipy/scipy/blob/main/LICENSE.txt) |
| aiohttp | Async HTTP transport | [Apache-2.0 AND MIT](https://github.com/aio-libs/aiohttp/blob/master/LICENSE.txt) |
| yarl | URL handling | [Apache-2.0](https://github.com/aio-libs/yarl/blob/master/LICENSE) |
| smac (search extra) | Bayesian search | [BSD-3-Clause](https://github.com/automl/SMAC3/blob/main/LICENSE.txt) |
| ConfigSpace (search extra) | Search configuration space | [BSD-3-Clause; includes NetworkX notices](https://github.com/automl/ConfigSpace/blob/main/LICENSE) |
| gepa (search extra) | Reflective prompt refinement | [MIT](https://github.com/gepa-ai/gepa/blob/main/LICENSE) |
| pytest (test extra) | Tests | [MIT](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |
| pytest-asyncio (test extra) | Async tests | [Apache-2.0](https://github.com/pytest-dev/pytest-asyncio/blob/main/LICENSE) |
| cryptography (test extra) | Ephemeral TLS test certificates | [Apache-2.0 OR BSD-3-Clause](https://github.com/pyca/cryptography/blob/main/LICENSE) |

The separate runtime distribution includes the fixed tokenizer rank data and its
provenance notices. Optional native model adapters may load separately obtained
weights, which have their own model licenses. Installing this compiler grants no
rights to third-party model weights or remote services. NumPy and SciPy wheels
can contain additional compiled libraries; their complete wheel notices must
travel with any redistribution, not only this summary.
