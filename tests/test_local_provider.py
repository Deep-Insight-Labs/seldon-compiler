"""Real customer HTTP/TLS boundaries, with deterministic model responses."""

import asyncio
import socket
import ssl
from datetime import UTC, datetime, timedelta

import aiohttp
import pytest
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from provider_cases import model, payload, policy, response, server
from pydantic import ValidationError

from seldon_compiler.local_models import ModelPrices, NetworkPolicy, SecretReference
from seldon_compiler.local_provider import LocalProvider, ProviderCallError


def test_config_rejects_literal_keys_and_nonfinite_prices():
    assert model("https://customer.example/v1/chat/completions").prices is None
    for raw in ({"value": "SECRET"}, {"env": "KEY", "file": "/secret"}, {}):
        with pytest.raises(ValidationError) as exc:
            SecretReference.model_validate(raw)
        assert "SECRET" not in str(exc.value)
    for price in (-1, "NaN", "Infinity"):
        with pytest.raises(ValidationError):
            ModelPrices(
                input_per_million=price,
                output_per_million=1,
                source="operator",
                observed_at="2026-11-30T00:00:00Z",
            )


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://user:SECRET@model.example/v1",
        "https://model.example/v1?key=SECRET",
        "https://model.example/v1#SECRET",
        "file:///secret",
        "https://model.example\\@metadata.invalid/",
        "https://model.example/\nSECRET",
    ],
)
def test_endpoint_refuses_embedded_authority(endpoint):
    with pytest.raises(ValidationError) as exc:
        model(endpoint)
    assert "SECRET" not in str(exc.value)


def test_all_roles_use_real_tls_and_no_ambient_proxy(monkeypatch, certificate):
    monkeypatch.setenv("MODEL_KEY", "synthetic-bearer-secret")
    monkeypatch.setenv("HTTP_PROXY", "http://unapproved.invalid:1")
    seen = []
    context, cert = certificate

    async def handler(request):
        seen.append((request.headers.get("Authorization"), await request.json()))
        return web.json_response(response())

    async def run():
        async with server(handler, context) as numeric:
            endpoint = numeric.replace("127.0.0.1", "localhost")
            provider = LocalProvider(
                [model(endpoint, credential=SecretReference(env="MODEL_KEY"))],
                policy(endpoint, allowed_networks=("127.0.0.0/8", "::1/128"), ca_file=cert),
            )
            for role in (
                "reference",
                "generation",
                "evaluator",
                "construction",
                "reflection",
                "judge",
                "candidate",
            ):
                result = await provider.invoke(
                    "custom", payload(), role=role, operation_id=f"op:{role}"
                )
                assert result.output == {"label": "positive"}
                assert (result.input_tokens, result.output_tokens) == (9, 4)
                assert result.elapsed_ms >= 0

    asyncio.run(run())
    assert len(seen) == 7
    assert all(auth == "Bearer synthetic-bearer-secret" for auth, _ in seen)
    assert all(body["model"] == "uncatalogued-deployment" for _, body in seen)
    assert all("operation_id" not in body and "role" not in body for _, body in seen)


def test_file_secret_rotation_and_unknown_usage(tmp_path):
    secret = tmp_path / "key"
    secret.write_text("first-secret\n")
    seen = []

    async def handler(request):
        seen.append(request.headers.get("Authorization"))
        return web.json_response(response(usage={}))

    async def run():
        async with server(handler) as endpoint:
            provider = LocalProvider(
                [model(endpoint, credential=SecretReference(file=secret))],
                policy(endpoint, allow_loopback_http=True),
            )
            result = await provider.invoke(
                "custom", payload(), role="reference", operation_id="first"
            )
            assert result.input_tokens is None and result.output_tokens is None
            secret.write_text("second-secret")
            await provider.invoke("custom", payload(), role="reference", operation_id="second")

    asyncio.run(run())
    assert seen == ["Bearer first-secret", "Bearer second-secret"]


@pytest.mark.parametrize(
    "changes",
    [
        {"max_tokens": None},
        {"max_tokens": 0},
        {"max_tokens": 257},
        {"max_tokens": True},
        {"max_completion_tokens": 64},
        {"stream": True},
        {"model": "another-model"},
        {"endpoint": "https://other.invalid"},
        {"messages": [{"role": "user", "content": "x" * 9000}]},
    ],
)
def test_request_bounds_fail_before_dispatch(changes):
    seen = []

    async def handler(request):
        seen.append(True)
        return web.json_response(response())

    async def run():
        async with server(handler) as endpoint:
            provider = LocalProvider([model(endpoint)], policy(endpoint, allow_loopback_http=True))
            with pytest.raises(ProviderCallError) as exc:
                await provider.invoke(
                    "custom",
                    payload(**changes),
                    role="candidate",
                    operation_id="bounded",
                )
            assert exc.value.dispatched is False

    asyncio.run(run())
    assert seen == []


def test_plain_http_and_origin_need_explicit_permission():
    async def run():
        endpoint = "http://127.0.0.1:7/v1/chat/completions"
        for network in (
            policy(endpoint),
            NetworkPolicy(allowed_origins=("http://localhost:7",), allow_loopback_http=True),
        ):
            provider = LocalProvider([model(endpoint)], network)
            with pytest.raises(ProviderCallError) as exc:
                await provider.invoke("custom", payload(), role="candidate", operation_id="denied")
            assert exc.value.dispatched is False

    asyncio.run(run())


@pytest.mark.parametrize(
    "address",
    [
        "169.254.169.254",
        "100.100.100.200",
        "168.63.129.16",
        "::ffff:169.254.169.254",
        "fd00:ec2::254",
        "fd20:ce::254",
        "fe80::1",
        "0.0.0.0",
        "224.0.0.1",
    ],
)
def test_metadata_cannot_be_allowlisted(address):
    host = f"[{address}]" if ":" in address else address
    endpoint = f"https://{host}/v1/chat/completions"

    async def run():
        provider = LocalProvider(
            [model(endpoint)],
            policy(endpoint, allowed_networks=("0.0.0.0/0", "::/0"), timeout_seconds=0.5),
        )
        with pytest.raises(ProviderCallError) as exc:
            await provider.invoke("custom", payload(), role="candidate", operation_id="metadata")
        assert exc.value.code == "endpoint_not_allowed" and exc.value.dispatched is False

    asyncio.run(run())


def test_redirect_does_not_forward_credentials(monkeypatch):
    monkeypatch.setenv("MODEL_KEY", "SECRET-marker")
    received = []

    async def destination(request):
        received.append("destination")
        return web.json_response(response())

    async def run():
        async with server(destination) as other:

            async def redirect(request):
                received.append("source")
                return web.Response(status=307, headers={"Location": other})

            async with server(redirect) as endpoint:
                provider = LocalProvider(
                    [model(endpoint, credential=SecretReference(env="MODEL_KEY"))],
                    policy(endpoint, allow_loopback_http=True),
                )
                with pytest.raises(ProviderCallError) as exc:
                    await provider.invoke(
                        "custom", payload(), role="candidate", operation_id="redirect"
                    )
                assert exc.value.code == "provider_redirect_refused"

    asyncio.run(run())
    assert received == ["source"]


@pytest.mark.parametrize(
    "mode",
    ["http_error", "secret_echo", "malformed", "oversize", "throttle", "disconnect"],
)
def test_failures_are_bounded_safe_and_not_retried(monkeypatch, mode):
    monkeypatch.setenv("MODEL_KEY", "SECRET-marker")
    seen = []

    async def handler(request):
        seen.append(True)
        if mode == "disconnect":
            request.transport.close()
            return web.Response()
        if mode in {"http_error", "throttle"}:
            return web.Response(
                status=429 if mode == "throttle" else 500,
                text="SECRET-marker upstream /private/path",
            )
        if mode == "malformed":
            return web.Response(text="SECRET-marker {bad-json")
        if mode == "oversize":
            return web.Response(body=b"x" * 4097)
        return web.json_response(response({"key": "SECRET-marker"}))

    async def run():
        async with server(handler) as endpoint:
            provider = LocalProvider(
                [model(endpoint, credential=SecretReference(env="MODEL_KEY"))],
                policy(endpoint, allow_loopback_http=True, response_max_bytes=4096),
            )
            with pytest.raises(ProviderCallError) as exc:
                await provider.invoke("custom", payload(), role="candidate", operation_id="failure")
            assert "SECRET-marker" not in str(exc.value)
            assert "SECRET-marker" not in repr(exc.value.__dict__)
            assert exc.value.__context__ is None
            assert exc.value.dispatched is (None if mode == "disconnect" else True)
            assert exc.value.upstream_status == (
                None
                if mode == "disconnect"
                else 429
                if mode == "throttle"
                else 500
                if mode == "http_error"
                else 200
            )
            assert exc.value.execution_terminal is (mode != "disconnect")

    asyncio.run(run())
    assert seen == [True]


def test_forced_tool_normalization_and_capability_check():
    sent = []
    tool = {
        "type": "function",
        "function": {
            "name": "answer",
            "parameters": {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
            },
        },
    }
    requested = payload(tools=[tool], tool_choice="required", parallel_tool_calls=False)

    async def handler(request):
        sent.append(await request.json())
        return web.json_response(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "answer",
                                        "arguments": '{"label":"positive"}',
                                    },
                                }
                            ],
                        },
                    }
                ]
            }
        )

    async def run():
        async with server(handler) as endpoint:
            configured = model(endpoint)
            provider = LocalProvider([configured], policy(endpoint, allow_loopback_http=True))
            assert (
                await provider.invoke("custom", requested, role="candidate", operation_id="tools")
            ).output == {"label": "positive"}
            restricted = configured.model_copy(update={"capabilities": ("chat",)})
            provider = LocalProvider([restricted], policy(endpoint, allow_loopback_http=True))
            with pytest.raises(ProviderCallError):
                await provider.invoke(
                    "custom", requested, role="candidate", operation_id="no-tools"
                )

    asyncio.run(run())
    assert len(sent) == 1


def certificate_files(tmp_path, *, expired=False):
    key, cert = tmp_path / "key.pem", tmp_path / "cert.pem"
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(UTC)
    signed = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=2))
        .not_valid_after(now + timedelta(days=-1 if expired else 1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.DNSName("localhost"), x509.DNSName("model.example.test")]
            ),
            critical=False,
        )
        .sign(private_key, hashes.SHA256())
    )
    key.write_bytes(
        private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    key.chmod(0o600)
    cert.write_bytes(signed.public_bytes(serialization.Encoding.PEM))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context, cert


@pytest.fixture
def certificate(tmp_path):
    return certificate_files(tmp_path)


def test_custom_ca_and_hostname_validation(certificate):
    context, cert = certificate
    seen = []

    async def handler(request):
        seen.append(True)
        return web.json_response(response())

    async def run():
        async with server(handler, context) as numeric:
            endpoint = numeric.replace("127.0.0.1", "localhost")
            networks = ("127.0.0.0/8", "::1/128")
            provider = LocalProvider(
                [model(endpoint)],
                policy(endpoint, allowed_networks=networks, ca_file=cert),
            )
            assert (
                await provider.invoke("custom", payload(), role="candidate", operation_id="trusted")
            ).output == {"label": "positive"}
            for target, ca in ((endpoint, None), (numeric, cert)):
                provider = LocalProvider(
                    [model(target)],
                    policy(target, allowed_networks=networks, ca_file=ca),
                )
                with pytest.raises(ProviderCallError) as exc:
                    await provider.invoke(
                        "custom", payload(), role="candidate", operation_id="bad-tls"
                    )
                assert exc.value.dispatched is False

    asyncio.run(run())
    assert seen == [True]


def test_dns_rebinding_checked_at_connection(certificate, monkeypatch):
    context, cert = certificate
    destination = "127.0.0.1"
    seen = []

    async def resolve(self, host, port, family=socket.AF_INET):
        return [
            {
                "hostname": host,
                "host": destination,
                "port": port,
                "family": socket.AF_INET,
                "proto": socket.IPPROTO_TCP,
                "flags": socket.AI_NUMERICHOST,
            }
        ]

    monkeypatch.setattr(aiohttp.resolver.ThreadedResolver, "resolve", resolve)

    async def handler(request):
        seen.append(True)
        return web.json_response(response())

    async def run():
        nonlocal destination
        async with server(handler, context) as numeric:
            endpoint = numeric.replace("127.0.0.1", "model.example.test")
            provider = LocalProvider(
                [model(endpoint)],
                policy(endpoint, allowed_networks=("127.0.0.0/8",), ca_file=cert),
            )
            await provider.invoke("custom", payload(), role="candidate", operation_id="first")
            destination = "169.254.169.254"
            with pytest.raises(ProviderCallError) as exc:
                await provider.invoke("custom", payload(), role="candidate", operation_id="rebound")
            assert exc.value.code == "endpoint_not_allowed" and exc.value.dispatched is False

    asyncio.run(run())
    assert seen == [True]


def test_expired_certificate_is_rejected(tmp_path):
    context, expired = certificate_files(tmp_path, expired=True)
    seen = []

    async def handler(request):
        seen.append(True)
        return web.json_response(response())

    async def run():
        async with server(handler, context) as numeric:
            endpoint = numeric.replace("127.0.0.1", "localhost")
            provider = LocalProvider(
                [model(endpoint)],
                policy(
                    endpoint,
                    allowed_networks=("127.0.0.0/8", "::1/128"),
                    ca_file=expired,
                ),
            )
            with pytest.raises(ProviderCallError) as exc:
                await provider.invoke("custom", payload(), role="candidate", operation_id="expired")
            assert exc.value.code == "provider_tls_failed" and exc.value.dispatched is False

    asyncio.run(run())
    assert seen == []


def test_timeout_is_bounded_and_not_retried():
    seen = []

    async def handler(request):
        seen.append(True)
        await asyncio.sleep(0.1)
        return web.json_response(response())

    async def run():
        async with server(handler) as endpoint:
            provider = LocalProvider(
                [model(endpoint)],
                policy(endpoint, allow_loopback_http=True, timeout_seconds=0.02),
            )
            with pytest.raises(ProviderCallError) as exc:
                await provider.invoke("custom", payload(), role="candidate", operation_id="timeout")
            assert exc.value.code == "provider_timeout"
            assert exc.value.dispatched is None

    asyncio.run(run())
    assert seen == [True]


def test_missing_secret_fails_without_managed_fallback(monkeypatch):
    monkeypatch.delenv("MODEL_KEY", raising=False)

    async def run():
        endpoint = "http://127.0.0.1:7/v1/chat/completions"
        provider = LocalProvider(
            [model(endpoint, credential=SecretReference(env="MODEL_KEY"))],
            policy(endpoint, allow_loopback_http=True),
        )
        with pytest.raises(ProviderCallError) as exc:
            await provider.invoke("custom", payload(), role="judge", operation_id="missing")
        assert exc.value.code == "credential_unavailable" and exc.value.dispatched is False

    asyncio.run(run())


def test_http_hostname_requires_every_resolved_address_to_be_loopback(monkeypatch):
    async def resolve(self, host, port, family=socket.AF_INET):
        return [
            {
                "hostname": host,
                "host": address,
                "port": port,
                "family": socket.AF_INET,
                "proto": socket.IPPROTO_TCP,
                "flags": socket.AI_NUMERICHOST,
            }
            for address in ("127.0.0.1", "8.8.8.8")
        ]

    monkeypatch.setattr(aiohttp.resolver.ThreadedResolver, "resolve", resolve)

    async def run():
        endpoint = "http://model.example.test:7/v1/chat/completions"
        provider = LocalProvider([model(endpoint)], policy(endpoint, allow_loopback_http=True))
        with pytest.raises(ProviderCallError) as exc:
            await provider.invoke("custom", payload(), role="candidate", operation_id="http-dns")
        assert exc.value.code == "endpoint_not_allowed" and exc.value.dispatched is False

    asyncio.run(run())


@pytest.mark.parametrize("position", ["value", "key", "nested"])
def test_escaped_credential_reflection_is_rejected(monkeypatch, position):
    secret = 'synthetic-"quoted\\credential"'
    monkeypatch.setenv("MODEL_KEY", secret)
    reflected = {
        "value": {"value": secret},
        "key": {secret: "value"},
        "nested": {"items": [{"value": "prefix:" + secret + ":suffix"}]},
    }[position]

    async def handler(request):
        assert request.headers["Authorization"] == "Bearer " + secret
        return web.json_response(response(reflected))

    async def run():
        async with server(handler) as endpoint:
            provider = LocalProvider(
                [model(endpoint, credential=SecretReference(env="MODEL_KEY"))],
                policy(endpoint, allow_loopback_http=True),
            )
            with pytest.raises(ProviderCallError) as exc:
                await provider.invoke(
                    "custom",
                    payload(),
                    role="candidate",
                    operation_id="escaped-reflection",
                )
            assert exc.value.code == "provider_response_rejected"
            assert secret not in str(exc.value)
            assert secret not in repr(exc.value.__dict__)
            assert exc.value.__context__ is None

    asyncio.run(run())
