"""Explicit measured-candidate export through the independently owned runtime reader."""

from __future__ import annotations

import os
from importlib.metadata import version
from pathlib import Path

from pydantic import ValidationError
from seldon_runtime.artifact import (
    MAX_ARTIFACT_BYTES,
    RUNTIME_VERSION,
    Artifact,
    ArtifactError,
    ArtifactManifest,
    ModelRequirements,
    requires_dev6_reader,
)
from seldon_runtime.program_validation import validate_program

from .contracts import FunctionSpec, canonical, digest
from .run_files import FileError, assert_no_secrets, write_json


class ExportError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _execution_spec(spec, plan, include_examples):
    value = spec.model_dump(mode="json")
    value.pop("preparation", None)
    value["assumptions"] = []
    if value.get("evaluation"):
        value["evaluation"]["recording_examples_ref"] = None
        if not include_examples:
            value["evaluation"]["examples"] = []
    if not include_examples:
        value["inputs"] = {}
    try:
        prepared = FunctionSpec.model_validate(value)
        validate_program(plan, prepared)
        return prepared
    except (ValueError, TypeError, KeyError):
        if not include_examples:
            raise ExportError("artifact_examples_require_opt_in") from None
        raise ExportError("artifact_invalid") from None


def export_artifact(
    request,
    result,
    config,
    *,
    candidate_id: str,
    output: Path,
    include_examples: bool = False,
) -> Artifact:
    """Validate the complete data-only manifest before creating a fresh directory."""
    if result.request_digest != digest(request.model_dump(mode="json")) or result.spec is None:
        raise ExportError("result_identity_mismatch")
    alternatives = [item for item in result.alternatives if item.candidate_id == candidate_id]
    if len(alternatives) != 1 or not alternatives[0].eligible:
        raise ExportError("candidate_not_eligible")
    candidate = alternatives[0]
    if any(step.op == "generated_kernel" for step in candidate.plan.steps):
        raise ExportError("artifact_operation_unsupported")
    samples = candidate.evidence.get("samples")
    if type(samples) is not int or samples <= 0:
        raise ExportError("candidate_evidence_invalid")
    models = {model.id: model for model in config.models}
    required = {
        step.model for step in candidate.plan.steps if step.op in {"llm", "choice", "extract"}
    }
    if candidate.plan.fallback:
        required.update(call.model for call in result.spec.calls)
    if not required <= models.keys():
        raise ExportError("model_not_configured")
    spec = _execution_spec(result.spec, candidate.plan, include_examples)
    input_evidence = None
    try:
        if candidate.evidence.get("input_admission") is not None:
            from .input_admission import validate_summary

            input_evidence = {
                "version": "compiler-input-evidence-v1",
                "candidate_id": candidate_id,
                "input_admission": validate_summary(candidate.evidence["input_admission"]),
            }
            assert_no_secrets(input_evidence, config.models)
        requirements = {
            name: ModelRequirements(
                protocol=models[name].protocol,
                capabilities=models[name].capabilities,
                context_length=models[name].context_length,
                max_output_tokens=models[name].max_output_tokens,
                revision=models[name].revision,
                **(
                    {
                        "upstream_model": models[name].upstream_model,
                        "native_modes": models[name].native_modes,
                        "native_profile": models[name].native_profile,
                        "native_answers": models[name].native_answers,
                        "native_max_levels": models[name].native_max_levels,
                    }
                    if models[name].protocol != "openai-chat-completions"
                    else {}
                ),
            ).model_dump(mode="json")
            for name in sorted(required)
        }
        raw = {
            "version": "compiler-artifact-v1",
            "compiler_version": version("seldon-compiler"),
            "runtime_version": (
                RUNTIME_VERSION
                if requires_dev6_reader(candidate.plan)
                else "0.1.1.dev5"
                if spec.input_checks is not None
                else "0.1.1.dev4"
            ),
            "optimizer_contract_version": request.semantics.optimizer_contract_version,
            "instruction_envelope": request.semantics.instruction_envelope,
            "conditional": request.semantics.conditional_workflows_enabled,
            "spec": spec.model_dump(mode="json"),
            "plan": candidate.plan.model_dump(mode="json"),
            "models": requirements,
            "evidence": {
                "candidate_id": candidate_id,
                "evaluation_semantics": request.semantics.evaluation_semantics,
                "samples": samples,
            },
            "spec_digest": spec.digest,
            "plan_digest": candidate.plan.digest,
        }
        raw["manifest_digest"] = digest(raw)
        assert_no_secrets(raw, config.models)
        ArtifactManifest.model_validate(raw)
        artifact = Artifact(canonical(raw).encode())
    except FileError as exc:
        raise ExportError(exc.code) from None
    except (ArtifactError, ValidationError, ValueError, TypeError, KeyError):
        raise ExportError("artifact_invalid") from None
    output = Path(output)
    # Atomic exclusive mkdir is the claim. Rename would replace another owner's
    # empty directory if it appeared after an existence check.
    try:
        output.mkdir(mode=0o700)
    except FileExistsError:
        raise ExportError("artifact_output_must_be_new") from None
    except OSError:
        raise ExportError("artifact_write_failed") from None
    try:
        write_json(output / "manifest.json", raw, limit=MAX_ARTIFACT_BYTES)
        if input_evidence is not None:
            write_json(output / "evidence.json", input_evidence, limit=32768)
        parent_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    except FileError:
        raise ExportError("artifact_write_failed") from None
    except OSError:
        raise ExportError("artifact_write_failed") from None
    # An I/O failure leaves the claimed private directory for inspection; never
    # delete files another actor might have placed there, or overwrite on retry.
    return artifact
