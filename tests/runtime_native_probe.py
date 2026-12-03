"""Fresh-process native artifact consumer: no compiler or Seldon service calls."""

import asyncio
import importlib.abc
import json
import sys
import urllib.request

from seldon_runtime.artifact import RuntimeBinding, load_artifact
from seldon_runtime.native_adapter import native_request, normalize_native
from seldon_runtime.tool_wire import decode_output


class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"seldon", "seldon_compiler", "seldon_sdk"}:
            raise AssertionError("runtime imported compiler/platform")


async def main():
    sys.meta_path.insert(0, NoCompiler())
    artifact = load_artifact(sys.argv[1])
    endpoint, kind = sys.argv[2:]
    bindings = {}
    for name, requirements in artifact.manifest.models.items():

        async def invoke(payload, requirements=requirements):
            native = requirements.protocol != "openai-chat-completions"
            wire = native_request(requirements, payload)[1] if native else payload

            def send():
                request = urllib.request.Request(
                    endpoint,
                    data=json.dumps(wire).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request, timeout=10) as response:
                    return json.load(response)

            raw = await asyncio.to_thread(send)
            return (
                normalize_native(requirements, payload, raw)
                if native
                else decode_output(raw, payload)
            )

        bindings[name] = RuntimeBinding(requirements, invoke)
    inputs = ["bill please", "support please"] if kind == "choice" else ["Ada case", "Bo case"]
    outputs = [(await artifact.run({"text": text}, bindings=bindings)).output for text in inputs]
    print(json.dumps({"outputs": outputs}))


if __name__ == "__main__":
    asyncio.run(main())
