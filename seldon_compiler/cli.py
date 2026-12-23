"""Local compiler entrypoint; no hosted credentials, service clients, or deployment."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from .artifact_export import ExportError, export_artifact
from .cli_messages import EVIDENCE_VALUE_CODES, INPUT_VALUE_CODES, message_for
from .compile_contract import (
    CompileRequest,
    CompileResult,
    LocalConfiguration,
    validate_configuration,
)
from .contracts import digest
from .input_admission import (
    InputAdmissionError,
    validate_evaluation_inputs,
    validate_provided_inputs,
)
from .local_provider import LocalProvider, ProviderCallError
from .local_state import LocalRunStore, LocalStateError
from .run_files import (
    FileError,
    assert_no_secrets,
    private_directory,
    read_json,
    read_jsonl,
    run_identity,
    write_json,
)


class _Failure(ValueError):
    def __init__(self, code, status=2):
        self.code, self.status = code, status


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally repeats untrusted argument values in its error text.
        raise _Failure("arguments_invalid")


def _parser():
    parser = _Parser(prog="seldon-compiler", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    for name in ("validate", "compile", "resume", "inspect", "export"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        if name in {"validate", "compile", "resume"}:
            command.add_argument("--request", type=Path, required=name != "resume")
            command.add_argument("--examples", type=Path)
        if name != "validate":
            command.add_argument("--run-dir", type=Path, required=True)
        if name == "export":
            command.add_argument("--candidate", required=True)
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--include-examples", action="store_true")
    return parser


def _load_request(path):
    try:
        return CompileRequest.model_validate(read_json(path))
    except (ValueError, TypeError):
        raise _Failure("input_invalid") from None


def _with_examples(request, path):
    if path is None:
        return request
    rows = read_jsonl(path)
    if request.dataset.inputs is not None and tuple(request.dataset.inputs) != rows:
        raise _Failure("examples_conflict")
    raw = request.model_dump(mode="json")
    raw["dataset"]["inputs"] = rows
    try:
        return CompileRequest.model_validate(raw)
    except ValueError:
        raise _Failure("input_invalid") from None


def _load_configuration(path):
    try:
        return LocalConfiguration.model_validate(read_json(path))
    except (ValueError, TypeError):
        raise _Failure("configuration_invalid") from None


def _validate(request, config):
    validate_evaluation_inputs(request.spec, policy=request.semantics.input_admission_policy)
    validate_provided_inputs(
        request.spec,
        request.dataset.inputs,
        policy=request.semantics.input_admission_policy,
    )
    from .preparation import check_supplied_partition

    try:
        # Supplied-row counts are a request problem; catch them before any run state.
        check_supplied_partition(request)
    except ValueError as exc:
        raise _Failure(_value_code(exc) or "input_invalid") from None
    try:
        validate_configuration(request, config)
        assert_no_secrets(request.model_dump(mode="json"), config.models)
    except FileError as exc:
        raise _Failure(exc.code) from None
    except ValueError as exc:
        # validate_configuration raises fixed codes; keep the specific one for the user.
        raise _Failure(_value_code(exc) or "configuration_invalid") from None


def _value_code(exc):
    """A known fixed code from a plain ValueError, never its free-form text."""
    code = exc.args[0] if len(exc.args) == 1 else None
    return code if code in INPUT_VALUE_CODES | EVIDENCE_VALUE_CODES else None


def _load_run(directory, config):
    private_directory(directory)
    request = _load_request(directory / "request.json")
    _validate(request, config)
    expected = {
        "version": "compiler-run-v1",
        "identity": run_identity(request, config),
        "request_digest": digest(request.model_dump(mode="json")),
    }
    if read_json(directory / "manifest.json") != expected:
        raise _Failure("run_identity_mismatch")
    return request


def _read_result(directory, request, config):
    path = directory / "result.json"
    if not path.exists() and not path.is_symlink():
        return None
    try:
        raw = read_json(path)
        assert_no_secrets(raw, config.models)
        result = CompileResult.model_validate(raw)
        if result.request_digest != digest(request.model_dump(mode="json")):
            raise ValueError
        return result
    except FileError:
        raise
    except (ValueError, TypeError):
        raise _Failure("result_invalid") from None


def _result_status(result):
    return 130 if result.status == "cancelled" else 4 if result.status == "partial" else 0


def _summary(result):
    return {
        "status": result.status,
        "request_digest": result.request_digest,
        "stop_reason": result.stop_reason,
        "alternatives": [
            {"candidate_id": item.candidate_id, "eligible": item.eligible}
            for item in result.alternatives
        ],
    }


def _save_result(directory, result, config):
    raw = result.model_dump(mode="json")
    assert_no_secrets(raw, config.models)
    # result is authoritative; report.json is a convenience view, not resume state.
    write_json(directory / "report.json", result.report)
    write_json(directory / "result.json", raw)


async def _execute(args, request, config):
    from .compile import compile

    directory = args.run_dir
    identity = run_identity(request, config)
    async with LocalRunStore(directory, identity=identity, limits=request.limits) as store:
        if args.command == "compile":
            write_json(directory / "request.json", request.model_dump(mode="json"))
            write_json(
                directory / "manifest.json",
                {
                    "version": "compiler-run-v1",
                    "identity": identity,
                    "request_digest": digest(request.model_dump(mode="json")),
                },
            )
        else:
            # Check again under the exclusive writer after acquiring it.
            _load_run(directory, config)
        previous = _read_result(directory, request, config)
        if previous is not None and previous.status in {"completed", "no_alternative"}:
            return previous

        async def progress(event):
            assert_no_secrets(event, config.models)
            summary = {
                key: event[key]
                for key in (
                    "kind",
                    "phase",
                    "candidate",
                    "reason",
                    "stage",
                    "round",
                    "fidelity",
                    "count",
                    "input_rejections",
                    "input_schema_rejections",
                    "input_admission",
                )
                if key in event
            }
            print(
                json.dumps({"status": "progress", **summary}, allow_nan=False),
                file=sys.stderr,
                flush=True,
            )

        try:
            result = await compile(
                request,
                provider=LocalProvider(list(config.models), config.network),
                state_store=store,
                on_event=progress,
            )
        except asyncio.CancelledError:
            # The core drains provider settlement before cancellation reaches this boundary.
            result = CompileResult(
                request_digest=digest(request.model_dump(mode="json")),
                status="cancelled",
                spec=previous.spec if previous else None,
                alternatives=previous.alternatives if previous else (),
                report={
                    **(previous.report if previous else {}),
                    "unfinished_measurements": True,
                    "usage_state": "retained_in_local_store",
                },
                stop_reason="cancelled",
            )
            _save_result(directory, result, config)
            raise
        if result.request_digest != digest(request.model_dump(mode="json")):
            raise _Failure("result_identity_mismatch", 3)
        _save_result(directory, result, config)
        return result


def _run(args):
    config = _load_configuration(args.config)
    if args.command in {"validate", "compile"}:
        request = _with_examples(_load_request(args.request), args.examples)
        _validate(request, config)
    else:
        request = _load_run(args.run_dir, config)
        if args.command == "resume":
            supplied = _with_examples(
                _load_request(args.request) if args.request is not None else request, args.examples
            )
            if digest(supplied.model_dump(mode="json")) != digest(request.model_dump(mode="json")):
                raise _Failure("run_identity_mismatch")
    if args.command == "validate":
        return 0, {"status": "valid", "request_digest": digest(request.model_dump(mode="json"))}
    if args.command == "compile":
        if args.run_dir.exists() or args.run_dir.is_symlink():
            raise _Failure("run_directory_must_be_new")
        private_directory(args.run_dir, create=True)
    if args.command in {"compile", "resume"}:
        result = asyncio.run(_execute(args, request, config))
        return _result_status(result), _summary(result)
    result = _read_result(args.run_dir, request, config)
    if result is None:
        return 4, {"status": "incomplete", "error": "result_unavailable"}
    if args.command == "inspect":
        return _result_status(result), _summary(result)
    artifact = export_artifact(
        request,
        result,
        config,
        candidate_id=args.candidate,
        output=args.output,
        include_examples=args.include_examples,
    )
    return 0, {
        "status": "exported",
        "candidate_id": args.candidate,
        "manifest_digest": artifact.manifest.manifest_digest,
    }


_RESOURCE_CODES = {
    "call_limit",
    "output_token_limit",
    "cost_limit",
    "time_limit",
    "protected_time_limit",
    "unresolved_attempt",
    "attempt_already_sent",
    "usage_bound_exceeded",
    "invalid_clock",
    "clock_rollback",
    "concurrency_limit",
}
_INPUT_CODES = {
    "invalid_run_identity",
    "run_identity_mismatch",
    "private_run_directory_required",
    "invalid_run_directory",
    "price_required",
}


def main(argv=None):
    correlation = str(uuid4())
    detail = None
    try:
        status, output = _run(_parser().parse_args(argv))
        print(json.dumps(output, allow_nan=False))
        return status
    except SystemExit as exc:
        return int(exc.code or 0)
    except KeyboardInterrupt:
        code, status = "cancelled", 130
    except _Failure as exc:
        code, status = exc.code, exc.status
    except InputAdmissionError as exc:
        code, status, detail = exc.code, 2, exc.detail
    except FileError as exc:
        code, status = exc.code, 3 if exc.code == "local_write_failed" else 2
    except ExportError as exc:
        code, status = exc.code, 3 if exc.code == "artifact_write_failed" else 2
    except LocalStateError as exc:
        code = exc.code
        status = 4 if code in _RESOURCE_CODES else 2 if code in _INPUT_CODES else 3
    except ProviderCallError as exc:
        code, status = exc.code, 3
        if type(exc.upstream_status) is int:
            detail = {"upstream_status": exc.upstream_status}
    except ValidationError:
        code, status = "input_invalid", 2
    except Exception as exc:  # noqa: BLE001 - sanitize the CLI process boundary.
        known = _value_code(exc) if type(exc) is ValueError else None
        if known in EVIDENCE_VALUE_CODES:
            code, status = known, 4
        elif known is not None:
            code, status = known, 2
        else:
            logging.getLogger(__name__).error(
                "compiler_execution_failed",
                extra={
                    "operation": "compiler_execution_failed",
                    "correlation_id": correlation,
                    "error_type": type(exc).__name__,
                },
            )
            code, status = "execution_failed", 3
    print(
        json.dumps(
            {
                "status": "failed",
                "error": code,
                "message": message_for(code),
                "correlation_id": correlation,
                **({"detail": detail} if detail is not None else {}),
            }
        )
    )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
