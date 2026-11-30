"""Deterministic local endpoint and model factories shared by boundary tests."""

import json
from contextlib import asynccontextmanager

from aiohttp import web
from seldon_compiler.local_models import LocalModel, NetworkPolicy
from yarl import URL


def model(endpoint, **kwargs):
    return LocalModel(
        id="custom",
        upstream_model="uncatalogued-deployment",
        endpoint=endpoint,
        protocol="openai-chat-completions",
        capabilities=("chat", "structured_output", "tools"),
        context_length=8192,
        max_output_tokens=256,
        **kwargs,
    )


def policy(endpoint, **kwargs):
    return NetworkPolicy(allowed_origins=(str(URL(endpoint).origin()),), **kwargs)


def payload(**kwargs):
    return {
        "messages": [{"role": "user", "content": "classify positive"}],
        "max_tokens": 64,
        **kwargs,
    }


def response(output=None, **kwargs):
    return {
        "choices": [
            {
                "message": {"content": json.dumps(output or {"label": "positive"})},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 4},
        **kwargs,
    }


@asynccontextmanager
async def server(handler, context=None):
    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=context).start()
    scheme = "https" if context else "http"
    try:
        yield f"{scheme}://127.0.0.1:{runner.addresses[0][1]}/v1/chat/completions"
    finally:
        await runner.cleanup()
