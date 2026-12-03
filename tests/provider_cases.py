"""Deterministic local endpoint and model factories shared by boundary tests."""

import json
from contextlib import asynccontextmanager

from aiohttp import web
from yarl import URL

from seldon_compiler.local_models import LocalModel, NetworkPolicy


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


def native_model(endpoint, *, protocol="system_one", **kwargs):
    values = {
        "id": "native",
        "upstream_model": "system-one-deployment"
        if protocol == "system_one"
        else "fastino/gliner2.5-multi-v1",
        "endpoint": endpoint,
        "protocol": protocol,
        "capabilities": ("choice",) if protocol == "system_one" else ("extract",),
        "native_modes": ("legacy", "pairs")
        if protocol == "system_one"
        else ("legacy", "spans", "records"),
        "native_answers": ("choice", "boolean", "noul", "score")
        if protocol == "system_one"
        else (),
        "context_length": 8192,
        "max_output_tokens": 256,
        "revision": "qualified-deployment-1",
    }
    return LocalModel(**(values | kwargs))


def native_payload(kind="choice", **changes):
    primitive = (
        {
            "kind": "choice",
            "config": {
                "questions": {"release": {"type": "choice", "options": ["retain", "exclude"]}}
            },
        }
        if kind == "choice"
        else {
            "kind": "extract",
            "source": "Ada works here",
            "config": {"mode": "spans", "labels": {"PERSON": "A person's name"}},
        }
    )
    return payload(primitive=primitive, **changes)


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
