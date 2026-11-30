"""Bounded customer HTTP provider. No credential custody, retries or paid admission.

Network policy is trusted operator configuration. Public aiohttp resolver and
socket-factory hooks check numeric destinations at connection time, retaining the
original TLS hostname. The caller reserves its exact output bound before invoke.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import socket
import ssl
import time
from dataclasses import dataclass
from typing import Any

import aiohttp
from aiohttp.abc import AbstractResolver
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from seldon_runtime.contracts import RequestContract, canonical
from seldon_runtime.output_budget import MARKER, REQUEST, resolve
from seldon_runtime.tool_wire import decode_output, output_tool, request_schema

from .local_models import LocalModel, NetworkPolicy, SecretReference, endpoint_url

_CODES = frozenset(
    {
        "model_not_configured",
        "provider_configuration_changed",
        "invocation_identity_invalid",
        "request_invalid",
        "model_capability_unsupported",
        "token_limit",
        "endpoint_not_allowed",
        "credential_unavailable",
        "tls_configuration_invalid",
        "provider_tls_failed",
        "provider_connection_failed",
        "provider_timeout",
        "provider_transport_failed",
        "provider_redirect_refused",
        "provider_http_failed",
        "provider_response_too_large",
        "provider_response_invalid",
        "provider_response_rejected",
        "provider_refusal",
    }
)
_METADATA = frozenset(
    ipaddress.ip_address(value)
    for value in (
        "169.254.169.254",
        "100.100.100.200",
        "168.63.129.16",
        "fd00:ec2::254",
        "fd20:ce::254",
    )
)
_WIRE_FIELDS = frozenset(
    {
        "messages",
        "temperature",
        "max_tokens",
        "response_format",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
    }
)


class ProviderCallError(ValueError):
    """Safe code and dispatch evidence only; never retains upstream exceptions."""

    def __init__(self, code: str, *, dispatched: bool | None):
        self.code = code if code in _CODES else "provider_transport_failed"
        self.dispatched = dispatched
        super().__init__(self.code)


@dataclass(frozen=True)
class ProviderResponse:
    output: Any
    input_tokens: int | None
    output_tokens: int | None
    elapsed_ms: float


def _address_allowed(value, policy, scheme):
    try:
        address = ipaddress.ip_address(value)
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            address = address.ipv4_mapped
        if isinstance(address, ipaddress.IPv6Address) and (
            address.sixtofour or address.teredo
        ):
            return False
        if (
            address in _METADATA
            or address.is_link_local
            or address.is_multicast
            or address.is_unspecified
        ):
            return False
        if scheme == "http":
            return policy.allow_loopback_http and address.is_loopback
        if address.is_reserved and not address.is_loopback:
            return False
        if address.is_global:
            return True
        return any(
            address in ipaddress.ip_network(network)
            for network in policy.allowed_networks
        )
    except ValueError:
        return False


class _PolicyResolver(AbstractResolver):
    def __init__(self, policy, scheme):
        self.policy, self.scheme = policy, scheme
        self.base = aiohttp.resolver.ThreadedResolver()

    async def resolve(self, host, port=0, family=socket.AF_INET):
        results = await self.base.resolve(host, port, family)
        if (
            not results
            or len(results) > 32
            or any(
                not _address_allowed(row["host"], self.policy, self.scheme)
                for row in results
            )
        ):
            raise ProviderCallError("endpoint_not_allowed", dispatched=False)
        return results

    async def close(self):
        await self.base.close()


def _socket_factory(policy, scheme):
    def create(info):
        family, kind, protocol, _, address = info
        if not _address_allowed(address[0], policy, scheme):
            raise ProviderCallError("endpoint_not_allowed", dispatched=False)
        return socket.socket(family=family, type=kind, proto=protocol)

    return create


def _secret(reference: SecretReference | None):
    if reference is None:
        return None
    value = None
    try:
        if reference.env is not None:
            value = os.environ.get(reference.env)
        else:
            with reference.file.open("rb") as handle:
                data = handle.read(16385)
            if len(data) <= 16384:
                value = data.decode("utf-8")
    except (OSError, UnicodeError):
        pass
    if value is not None:
        value = value.strip()
    if not value or len(value) > 16384 or re.search(r"[^\x21-\x7e]", value):
        raise ProviderCallError("credential_unavailable", dispatched=False)
    return value


def _tls(policy):
    context = None
    try:
        context = ssl.create_default_context(
            cafile=str(policy.ca_file) if policy.ca_file else None
        )
    except (OSError, ValueError):
        pass
    if context is None:
        raise ProviderCallError("tls_configuration_invalid", dispatched=False)
    return context


def prepare_request(model: LocalModel, payload: dict) -> dict:
    """Validate and freeze the exact bounded wire request before local admission."""
    code = None
    prepared = None
    try:
        body = dict(payload)
        if body.pop(MARKER, REQUEST) != REQUEST or set(body) - _WIRE_FIELDS:
            raise ValueError
        if (
            type(body.get("max_tokens")) is not int
            or not 1 <= body["max_tokens"] <= model.max_output_tokens
        ):
            raise ProviderCallError("token_limit", dispatched=False)
        request = RequestContract.model_validate(
            {"id": "local", "model": model.upstream_model, **body}
        )
        tool = output_tool(body)
        if (tool and "tools" not in model.capabilities) or (
            body.get("response_format")
            and "structured_output" not in model.capabilities
        ):
            raise ProviderCallError("model_capability_unsupported", dispatched=False)
        prepared = request.model_dump(exclude={"id", "model"}, exclude_none=True)
        prepared, _, _ = resolve(
            prepared,
            model,
            REQUEST,
            body=lambda value, _: value,
            estimator_for=lambda _: None,
        )
        if len(canonical(prepared).encode()) > 262144:
            raise ValueError
        # Include all instructions/schema fields, not just message text, in this
        # new local provider's conservative context check.
        if (
            len(canonical(prepared).encode())
            + 256 * len(prepared["messages"])
            + prepared["max_tokens"]
            > model.context_length
        ):
            raise ProviderCallError("token_limit", dispatched=False)
    except ProviderCallError as exc:
        code = exc.code
    except (ValueError, TypeError, KeyError, ValidationError):
        code = "request_invalid"
    if code:
        raise ProviderCallError(code, dispatched=False)
    return {"model": model.upstream_model, **prepared}


def _contains_secret(value, secret):
    if secret is None:
        return False
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str) and secret in item:
            return True
        if isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return False


def _decode(data, request, secret):
    code, result = None, None
    try:
        raw = json.loads(data)
        canonical(raw)  # Keep non-finite JSON outside the provider response contract.
        if _contains_secret(raw, secret):
            raise ProviderCallError("provider_response_rejected", dispatched=True)
        choices = raw["choices"]
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError
        if choices[0].get("finish_reason") == "content_filter" or choices[0][
            "message"
        ].get("refusal"):
            raise ProviderCallError("provider_refusal", dispatched=True)
        output = decode_output(raw, request)
        if _contains_secret(output, secret):
            raise ProviderCallError("provider_response_rejected", dispatched=True)
        schema = request_schema(request)
        if schema is not None and not Draft202012Validator(schema).is_valid(output):
            raise ValueError
        usage = raw.get("usage") or {}
        if not isinstance(usage, dict):
            usage = {}
        tokens = tuple(
            value if type(value) is int and value >= 0 else None
            for value in (usage.get("prompt_tokens"), usage.get("completion_tokens"))
        )
        result = output, *tokens
    except ProviderCallError as exc:
        code = exc.code
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        RecursionError,
    ):
        code = "provider_response_invalid"
    if code:
        raise ProviderCallError(code, dispatched=True)
    return result


class LocalProvider:
    def __init__(self, models: list[LocalModel], network: NetworkPolicy):
        configured = [LocalModel.model_validate(item.model_dump()) for item in models]
        if len({item.id for item in configured}) != len(configured):
            raise ValueError("model_id_duplicate")
        self.models = {item.id: item for item in configured}
        self.network = NetworkPolicy.model_validate(network.model_dump())

    async def invoke(
        self, model_id: str, payload: dict, *, role: str, operation_id: str
    ) -> ProviderResponse:
        if (
            not isinstance(role, str)
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", role)
            or not isinstance(operation_id, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9:._/-]{0,255}", operation_id)
        ):
            raise ProviderCallError("invocation_identity_invalid", dispatched=False)
        model = self.models.get(model_id)
        if model is None:
            raise ProviderCallError("model_not_configured", dispatched=False)
        url = endpoint_url(model.endpoint)
        if str(url.origin()) not in self.network.allowed_origins or (
            url.scheme == "http" and not self.network.allow_loopback_http
        ):
            raise ProviderCallError("endpoint_not_allowed", dispatched=False)
        # aiohttp skips its resolver for literals; validate them here and again
        # in socket_factory, with the same address policy used for DNS answers.
        literal = None
        try:
            literal = ipaddress.ip_address(url.host)
        except ValueError:
            pass
        if literal is not None and not _address_allowed(
            str(literal), self.network, url.scheme
        ):
            raise ProviderCallError("endpoint_not_allowed", dispatched=False)
        request = prepare_request(model, payload)
        secret = await asyncio.to_thread(_secret, model.credential)
        context = await asyncio.to_thread(_tls, self.network)
        timeout = self.network.timeout_seconds
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        }
        if secret is not None:
            headers["Authorization"] = "Bearer " + secret
        resolver = _PolicyResolver(self.network, url.scheme)
        connector = aiohttp.TCPConnector(
            resolver=resolver,
            socket_factory=_socket_factory(self.network, url.scheme),
            use_dns_cache=False,
            force_close=True,
            ssl=context,
            limit=1,
        )
        code, dispatched, output = None, None, None
        start = time.monotonic()
        try:
            async with (
                aiohttp.ClientSession(
                    connector=connector,
                    trust_env=False,
                    cookie_jar=aiohttp.DummyCookieJar(),
                    timeout=aiohttp.ClientTimeout(
                        total=timeout,
                        connect=min(10, timeout),
                        sock_connect=min(10, timeout),
                        sock_read=timeout,
                    ),
                    auto_decompress=False,
                ) as session,
                session.post(
                    url,
                    data=canonical(request).encode(),
                    headers=headers,
                    allow_redirects=False,
                ) as upstream,
            ):
                dispatched = True
                if 300 <= upstream.status < 400:
                    code = "provider_redirect_refused"
                elif upstream.status != 200:
                    code = "provider_http_failed"
                elif (
                    upstream.headers.get("Content-Encoding", "identity").lower()
                    != "identity"
                ):
                    code = "provider_response_invalid"
                elif (
                    upstream.content_length is not None
                    and upstream.content_length > self.network.response_max_bytes
                ):
                    code = "provider_response_too_large"
                else:
                    data = bytearray()
                    async for chunk in upstream.content.iter_chunked(65536):
                        data.extend(chunk)
                        if len(data) > self.network.response_max_bytes:
                            code = "provider_response_too_large"
                            break
                    if code is None:
                        output = _decode(data, request, secret)
        except ProviderCallError as exc:
            code, dispatched = exc.code, exc.dispatched
        except (
            aiohttp.ClientConnectorCertificateError,
            aiohttp.ClientConnectorSSLError,
        ):
            code, dispatched = "provider_tls_failed", False
        except aiohttp.ClientConnectorError:
            code, dispatched = "provider_connection_failed", False
        except TimeoutError:
            code = "provider_timeout"
        except (aiohttp.ClientError, OSError, ValueError):
            code = "provider_transport_failed"
        finally:
            await resolver.close()
        # Raise outside except blocks so upstream exceptions/request headers are
        # not reachable through __context__, even for callers inspecting errors.
        if code:
            raise ProviderCallError(code, dispatched=dispatched)
        return ProviderResponse(*output, elapsed_ms=(time.monotonic() - start) * 1000)
