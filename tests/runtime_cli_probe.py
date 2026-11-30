"""Runtime-only consumer fixture: stdlib HTTP to an explicitly supplied loopback peer.

SELDON_TEST_RUNTIME_PYTHON can select a separately prepared environment containing
only the public runtime. In the default test environment an import guard proves
that neither compiler nor platform imports are needed; that alone does not claim
those distributions are absent from disk.
"""

import asyncio
import importlib.abc
import ipaddress
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


class RuntimeOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {
            "seldon_compiler",
            "seldon",
            "celery",
            "redis",
            "sqlalchemy",
            "workos",
            "stripe",
            "azure",
        }:
            raise AssertionError("compiler_or_platform_import_forbidden")


sys.meta_path.insert(0, RuntimeOnly())

from seldon_runtime.artifact import Artifact, RuntimeBinding  # noqa: E402


async def run():
    artifact = Artifact(Path(sys.argv[1]).read_bytes())
    endpoint = sys.argv[2]
    parsed = urlsplit(endpoint)
    assert parsed.scheme == "http" and ipaddress.ip_address(parsed.hostname).is_loopback
    assert not parsed.username and not parsed.password and not parsed.query and not parsed.fragment
    key = os.environ["COMPILER_TEST_KEY"]
    opener = build_opener(ProxyHandler({}))

    def request(payload):
        body = json.dumps({"model": "uncatalogued-deployment", **payload}).encode()
        call = Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
        )
        with opener.open(call, timeout=10) as response:
            data = response.read(1024 * 1024)
        result = json.loads(data)
        return json.loads(result["choices"][0]["message"]["content"])

    async def invoke(payload):
        return await asyncio.to_thread(request, payload)

    bindings = {
        name: RuntimeBinding(requirements=required, invoke=invoke)
        for name, required in artifact.manifest.models.items()
    }
    outputs = []
    for text in ("bill runtime request", "support runtime request"):
        result = await artifact.run({"text": text}, bindings=bindings)
        outputs.append(result.output)
    assert outputs == [{"category": "billing"}, {"category": "other"}]
    print(json.dumps({"runtime_only_probe": "passed", "outputs": outputs}))


if __name__ == "__main__":
    asyncio.run(run())
