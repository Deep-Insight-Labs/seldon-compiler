"""Bounded local JSON and frozen identities; credentials never become run data."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path

from .contracts import canonical, digest
from .local_provider import ProviderCallError, _contains_secret, _secret

MAX_FILE_BYTES = 8 * 1024 * 1024


class FileError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise FileError("input_invalid")
        value[key] = item
    return value


def _finite(_):
    raise FileError("input_invalid")


def _read_bytes(path: Path, limit):
    fd = None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > limit:
            raise FileError("input_invalid")
        with os.fdopen(fd, "rb") as source:
            fd = None
            data = source.read(limit + 1)
        if len(data) > limit:
            raise FileError("input_invalid")
        return data
    except OSError:
        raise FileError("input_invalid") from None
    finally:
        if fd is not None:
            os.close(fd)


def _object(data):
    try:
        value = json.loads(data, object_pairs_hook=_unique, parse_constant=_finite)
        if not isinstance(value, dict):
            raise FileError("input_invalid")
        return value
    except (ValueError, TypeError, RecursionError):
        raise FileError("input_invalid") from None


def read_json(path: Path, *, limit=MAX_FILE_BYTES) -> dict:
    """No symlink/FIFO reads, duplicate keys, nonfinite values, or unbounded input."""
    return _object(_read_bytes(path, limit))


def read_jsonl(path: Path, *, limit=MAX_FILE_BYTES, max_rows=10000) -> tuple[dict, ...]:
    """Dataset records retain source order and grouping before identity is frozen."""
    lines = _read_bytes(path, limit).splitlines()
    if not lines or len(lines) > max_rows:
        raise FileError("input_invalid")
    rows = tuple(_object(line) for line in lines)
    if any(not isinstance(row.get("input"), dict) for row in rows):
        raise FileError("input_invalid")
    return rows


def _encoded(value, limit=MAX_FILE_BYTES):
    try:
        encoded = canonical(value).encode()
        if len(encoded) > limit:
            raise ValueError
        return encoded
    except (ValueError, TypeError, RecursionError):
        raise FileError("data_invalid") from None


def assert_no_secrets(value, models, *, require_credentials=False):
    """Check marked configured credentials in decoded JSON strings and keys.

    Missing credentials for unused models do not prevent a purely local operation.
    This is not a scanner for arbitrary personal data or unconfigured secrets.
    """
    try:
        normalized = json.loads(_encoded(value))
    except (ValueError, RecursionError):
        raise FileError("data_invalid") from None
    secrets = set()
    for model in models:
        try:
            secret = _secret(model.credential)
        except ProviderCallError:
            if require_credentials:
                raise FileError("credential_unavailable") from None
            continue
        if secret is not None:
            secrets.add(secret)
    if any(_contains_secret(normalized, secret) for secret in secrets):
        raise FileError("credential_in_data")


def write_json(path: Path, value, *, limit=MAX_FILE_BYTES):
    """Atomically replace a regular JSON file with a durable private file."""
    data = _encoded(value, limit)
    path = Path(path)
    temporary = None
    try:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise FileError("local_file_invalid")
        fd, name = tempfile.mkstemp(prefix=".write-", dir=path.parent)
        temporary = Path(name)
        with os.fdopen(fd, "wb") as destination:
            destination.write(data)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, path)
        temporary = None
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError:
        raise FileError("local_write_failed") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def private_directory(path: Path, *, create=False):
    try:
        if create:
            path.mkdir(mode=0o700)
        if path.is_symlink() or not path.is_dir():
            raise FileError("private_run_directory_required")
        metadata = path.stat()
        if metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
            raise FileError("private_run_directory_required")
    except OSError:
        raise FileError("private_run_directory_required") from None


def run_identity(request, config):
    return digest(
        {
            "version": "compiler-run-identity-v1",
            "request": request.model_dump(mode="json"),
            "models": [
                model.model_dump(mode="json", exclude={"credential"})
                for model in sorted(config.models, key=lambda model: model.id)
            ],
            "network": config.network.model_dump(mode="json"),
        }
    )
