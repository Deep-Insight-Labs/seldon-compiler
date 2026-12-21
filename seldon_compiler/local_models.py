"""Trusted local model configuration, separate from datasets and exported plans."""

from __future__ import annotations

import ipaddress
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)
from yarl import URL


class _Config(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, hide_input_in_errors=True, allow_inf_nan=False
    )


def endpoint_url(value: str) -> URL:
    if not isinstance(value, str) or re.search(r"[\s\\\x00-\x1f\x7f]", value):
        raise ValueError("endpoint_invalid")
    try:
        url = URL(value)
        if (
            url.scheme not in {"https", "http"}
            or not url.host
            or url.user is not None
            or url.password is not None
        ):
            raise ValueError
        if url.query_string or url.fragment or "?" in value or "#" in value:
            raise ValueError
        if "%" in url.raw_host or url.port is None or not 1 <= url.port <= 65535:
            raise ValueError
        return url
    except (ValueError, TypeError, UnicodeError):
        raise ValueError("endpoint_invalid") from None


class SecretReference(_Config):
    env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
    file: Path | None = None

    @model_validator(mode="after")
    def one_reference(self):
        if (self.env is None) == (self.file is None):
            raise ValueError("one_secret_reference_required")
        return self


class ModelPrices(_Config):
    input_per_million: Decimal = Field(ge=0, allow_inf_nan=False)
    output_per_million: Decimal = Field(ge=0, allow_inf_nan=False)
    currency: Literal["USD"] = "USD"
    source: str = Field(min_length=1, max_length=512)
    observed_at: AwareDatetime


class LocalModel(_Config):
    id: str = Field(min_length=1, max_length=256)
    upstream_model: str = Field(min_length=1, max_length=256)
    endpoint: str = Field(min_length=1, max_length=2048)
    protocol: Literal["openai-chat-completions", "fastino_gliner", "system_one"]
    capabilities: tuple[Literal["chat", "structured_output", "tools", "extract", "choice"], ...] = (
        Field(min_length=1, max_length=3)
    )
    native_modes: tuple[str, ...] = ()
    native_answers: tuple[str, ...] = ()
    native_max_levels: int = Field(default=10, strict=True, ge=2, le=10)
    native_profile: dict[str, Any] = Field(default_factory=dict)
    auth_header: Literal["Authorization", "X-API-Key", "api-key"] = "Authorization"
    param_aliases: dict[Literal["max_tokens"], Literal["max_completion_tokens"]] = Field(
        default_factory=dict
    )
    context_length: int = Field(strict=True, ge=1, le=100_000_000)
    max_output_tokens: int = Field(strict=True, ge=1, le=10_000_000)
    revision: str | None = Field(default=None, max_length=256)
    credential: SecretReference | None = None
    prices: ModelPrices | None = None

    @property
    def upstream_model_name(self) -> str:
        """Shared native wire/context adapters use the provider's model identity."""
        return self.upstream_model

    @model_serializer(mode="wrap")
    def compatible_dump(self, handler):
        value = handler(self)
        if not self.param_aliases:
            value.pop("param_aliases", None)
        if self.protocol == "openai-chat-completions":
            # Resume identities predate native metadata. New default fields must
            # not make an unchanged chat endpoint look like a different model.
            for key in (
                "native_modes",
                "native_answers",
                "native_max_levels",
                "native_profile",
            ):
                value.pop(key, None)
            if self.auth_header == "Authorization":
                value.pop("auth_header", None)
        return value

    @field_validator("endpoint")
    @classmethod
    def valid_endpoint(cls, value):
        return str(endpoint_url(value))

    @model_validator(mode="after")
    def valid_capabilities(self):
        if self.protocol == "openai-chat-completions":
            if (
                "chat" not in self.capabilities
                or set(self.capabilities) - {"chat", "structured_output", "tools"}
                or len(set(self.capabilities)) != len(self.capabilities)
                or self.native_modes
                or self.native_answers
                or self.native_profile
                or self.native_max_levels != 10
            ):
                raise ValueError("model_capabilities_invalid")
        else:
            from seldon_runtime.native_adapter import validate_native_model

            if self.param_aliases:
                raise ValueError("chat_parameter_alias_required")
            if not self.revision:
                raise ValueError("native_model_revision_required")
            validate_native_model(self)
        return self


class NetworkPolicy(_Config):
    allowed_origins: tuple[str, ...] = Field(min_length=1, max_length=128)
    allowed_networks: tuple[str, ...] = Field(default=(), max_length=128)
    allow_loopback_http: bool = Field(default=False, strict=True)
    ca_file: Path | None = None
    timeout_seconds: float = Field(default=60, gt=0, le=300, allow_inf_nan=False)
    response_max_bytes: int = Field(
        default=2 * 1024 * 1024, strict=True, ge=1024, le=8 * 1024 * 1024
    )
    # Opt-in local failure policies. The defaults keep the reviewed behaviour, in
    # which any received non-200 or usage overrun stops the run, and are omitted
    # from serialization so existing configuration identities are unchanged.
    received_error_policy: Literal["stop", "fail_row"] = "stop"
    usage_overrun_policy: Literal["stop", "record"] = "stop"
    connect_retries: int = Field(default=0, strict=True, ge=0, le=3)

    @model_serializer(mode="wrap")
    def compatible_dump(self, handler):
        value = handler(self)
        for key, default in (
            ("received_error_policy", "stop"),
            ("usage_overrun_policy", "stop"),
            ("connect_retries", 0),
        ):
            if value.get(key) == default:
                value.pop(key, None)
        return value

    @field_validator("allowed_origins")
    @classmethod
    def valid_origins(cls, values):
        origins = []
        for value in values:
            url = endpoint_url(value)
            if url.path not in {"", "/"}:
                raise ValueError("origin_invalid")
            origins.append(str(url.origin()))
        if len(origins) != len(set(origins)):
            raise ValueError("origin_duplicate")
        return tuple(origins)

    @field_validator("allowed_networks")
    @classmethod
    def valid_networks(cls, values):
        try:
            return tuple(str(ipaddress.ip_network(value, strict=True)) for value in values)
        except ValueError:
            raise ValueError("network_invalid") from None
