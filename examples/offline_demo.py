"""Run the whole compile -> inspect -> export -> runtime workflow with no API key.

    python examples/offline_demo.py [output-directory]

A small HTTP server on 127.0.0.1 stands in for two OpenAI-compatible models,
"large-model" and "small-model". Both answer with the same keyword rule and report
token usage; the small one is priced lower. The demo therefore shows how the
workflow and report fit together, not a real quality trade-off. Nothing leaves your
machine and no provider is charged.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from aiohttp import web

HERE = Path(__file__).resolve().parent
TOPICS = (
    "invoice address",
    "duplicate charge",
    "refund status",
    "error on upload",
    "app crash",
    "login loop",
    "office hours",
    "partnership idea",
    "product feedback",
    "open roles",
)
DEMO_KEY = "offline-demo-key-0123456789"


def category(text: str) -> str:
    text = text.lower()
    if any(word in text for word in ("invoice", "charge", "refund")):
        return "billing"
    if any(word in text for word in ("error", "crash", "login")):
        return "technical"
    return "other"


async def chat_completions(request: web.Request) -> web.Response:
    payload = await request.json()
    answer = {"category": category(payload["messages"][-1]["content"])}
    return web.json_response(
        {
            "choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 6},
        }
    )


def model(model_id: str, upstream: str, endpoint: str, input_price: str, output_price: str):
    return {
        "id": model_id,
        "upstream_model": upstream,
        "endpoint": endpoint,
        "protocol": "openai-chat-completions",
        "capabilities": ["chat", "structured_output"],
        "context_length": 8192,
        "max_output_tokens": 256,
        "credential": {"env": "OFFLINE_DEMO_KEY"},
        "prices": {
            "input_per_million": input_price,
            "output_per_million": output_price,
            "source": "illustrative prices for the offline demo",
            "observed_at": "2026-12-01T00:00:00Z",
        },
    }


def write_inputs(directory: Path, endpoint: str, origin: str) -> None:
    request = json.loads((HERE / "request.json").read_text())
    # Compare the original call against one cheaper model. Examples are supplied, so
    # no generation model is needed.
    request["roles"] = {"candidates": ["candidate"]}
    request["preferences"] = {"objective": "cost", "gepa": False}
    request["limits"] = {
        "max_calls": 3000,
        "max_output_tokens": 200000,
        "max_seconds": 600,
        "max_concurrency": 8,
    }
    config = {
        "version": "compiler-models-v1",
        "network": {"allowed_origins": [origin], "allow_loopback_http": True},
        "models": [
            model("reference", "large-model", endpoint, "2.50", "10.00"),
            model("candidate", "small-model", endpoint, "0.15", "0.60"),
        ],
    }
    # 280 independent examples exactly fill the default training (160), development
    # (40) and held-out confirmation (80) sets.
    rows = [
        {
            "input": {"text": f"Ticket {i}: question about {TOPICS[i % len(TOPICS)]}"},
            "group": f"t{i}",
        }
        for i in range(280)
    ]
    (directory / "request.json").write_text(json.dumps(request, indent=2))
    (directory / "models.json").write_text(json.dumps(config, indent=2))
    (directory / "examples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def cli(directory: Path, *args: str) -> dict:
    env = {**os.environ, "OFFLINE_DEMO_KEY": DEMO_KEY}
    env.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [sys.executable, "-m", "seldon_compiler.cli", *args],
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    result = json.loads(completed.stdout)
    if completed.returncode != 0:
        raise SystemExit(f"seldon-compiler {args[0]} failed: {json.dumps(result)}")
    return result


async def run_artifact(artifact_dir: Path, endpoint: str) -> list[dict]:
    """Execute the exported plan with only seldon-runtime and our own transport."""
    import aiohttp
    from seldon_runtime.artifact import RuntimeBinding, load_artifact

    artifact = load_artifact(artifact_dir)
    # Map each logical model in the plan to a real deployment you control.
    upstream = {"reference": "large-model", "candidate": "small-model"}
    async with aiohttp.ClientSession() as session:

        def binding(name, requirements):
            async def invoke(payload):
                body = {"model": upstream[name], **payload}
                headers = {"Authorization": "Bearer " + DEMO_KEY}
                async with session.post(endpoint, json=body, headers=headers) as response:
                    data = await response.json()
                return json.loads(data["choices"][0]["message"]["content"])

            return RuntimeBinding(requirements, invoke)

        bindings = {name: binding(name, req) for name, req in artifact.manifest.models.items()}
        outputs = []
        for text in ("I was charged twice this month", "The app crashes on start"):
            result = await artifact.run({"text": text}, bindings=bindings, timeout=30)
            outputs.append(result.output)
        return outputs


async def main(directory: Path) -> None:
    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat_completions)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    port = runner.addresses[0][1]
    origin = f"http://127.0.0.1:{port}"
    endpoint = origin + "/v1/chat/completions"
    try:
        directory.mkdir(mode=0o700)
        write_inputs(directory, endpoint, origin)
        print(f"Compiling in {directory} (under a minute)...", flush=True)
        common = ["--config", "models.json", "--run-dir", "run"]
        compiled = await asyncio.to_thread(
            cli,
            directory,
            "compile",
            "--request",
            "request.json",
            "--examples",
            "examples.jsonl",
            *common,
        )
        eligible = [a["candidate_id"] for a in compiled["alternatives"] if a["eligible"]]
        print(f"Status: {compiled['status']}; eligible alternatives: {len(eligible)}")
        if not eligible:
            return
        report = json.loads((directory / "run" / "report.json").read_text())
        pick = report["alternatives"][0]["report"]
        paired = pick["paired"]
        print(f"Quality relative to the original: {pick['quality_relative_to_reference']}")
        print(f"Cost per call relative to the original: {paired['cost_ratio']:.2f}x")
        print(f"p95 latency relative to the original: {paired['p95_ratio']:.2f}x")
        await asyncio.to_thread(
            cli, directory, "export", *common, "--candidate", eligible[0], "--output", "artifact"
        )
        outputs = await run_artifact(directory / "artifact", endpoint)
        print(f"Exported to {directory / 'artifact'}; runtime outputs: {json.dumps(outputs)}")
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "offline-demo").resolve()
    if target.exists():
        raise SystemExit(f"{target} already exists; choose a new output directory.")
    asyncio.run(main(target))
