"""Compiler exports are validated by the independent runtime reader before writing."""

import asyncio

import pytest
from seldon_runtime.artifact import Artifact, RuntimeBinding
from test_compile_contract import configuration, request

from seldon_compiler.artifact_export import ExportError, export_artifact
from seldon_compiler.compile_contract import CompiledAlternative, CompileResult
from seldon_compiler.contracts import Plan, Step, digest


def result_for(requested, **changes):
    plan = Plan(steps=[Step(id="answer", op="llm", model="custom", call="classify")], fallback=True)
    return CompileResult(
        request_digest=digest(requested.model_dump(mode="json")),
        status="completed",
        spec=requested.spec,
        alternatives=(
            CompiledAlternative(
                candidate_id="measured-1", plan=plan, eligible=True, evidence={"samples": 12}
            ),
        ),
        **changes,
    )


def test_export_produces_real_runtime_artifact_and_fallback_closure(tmp_path, function_spec):
    requested, config = request(function_spec), configuration()
    result = result_for(requested)
    output = tmp_path / "artifact"
    export_artifact(requested, result, config, candidate_id="measured-1", output=output)
    data = (output / "manifest.json").read_bytes()
    artifact = Artifact(data)
    assert set(artifact.manifest.models) == {"custom", "reference"}
    assert artifact.manifest.evidence.samples == 12
    assert artifact.manifest.spec.inputs == {}
    assert config.models[0].endpoint.encode() not in data
    calls = []

    async def invoke(payload):
        calls.append(payload)
        return {"category": "support"}

    bindings = {
        name: RuntimeBinding(requirements=required, invoke=invoke)
        for name, required in artifact.manifest.models.items()
    }
    execution = asyncio.run(artifact.run({"text": "question"}, bindings=bindings))
    assert execution.output == {"category": "support"}
    assert len(calls) == 1
    assert len(list(output.iterdir())) == 1


@pytest.mark.parametrize(
    "change", ["identity", "ineligible", "missing", "unknown_operation", "unmeasured"]
)
def test_invalid_selection_or_unsupported_runtime_plan_leaves_no_directory(
    tmp_path, function_spec, change
):
    requested, config = request(function_spec), configuration()
    result = result_for(requested)
    if change == "identity":
        result = result.model_copy(update={"request_digest": "0" * 64})
    elif change == "ineligible":
        result = result.model_copy(
            update={
                "alternatives": (result.alternatives[0].model_copy(update={"eligible": False}),)
            }
        )
    elif change == "unmeasured":
        result = result.model_copy(
            update={
                "alternatives": (
                    result.alternatives[0].model_copy(update={"evidence": {"samples": 0}}),
                )
            }
        )
    elif change == "unknown_operation":
        # The real runtime reader rejects unsupported code-bearing/native operators.
        alternative = result.alternatives[0]
        plan = alternative.plan.model_copy(
            update={
                "steps": [alternative.plan.steps[0].model_copy(update={"op": "generated_kernel"})]
            }
        )
        result = result.model_copy(
            update={"alternatives": (alternative.model_copy(update={"plan": plan}),)}
        )
    with pytest.raises(ExportError):
        export_artifact(
            requested,
            result,
            config,
            candidate_id="absent" if change == "missing" else "measured-1",
            output=tmp_path / "artifact",
        )
    assert not (tmp_path / "artifact").exists()


def test_export_never_overwrites_existing_directory(tmp_path, function_spec):
    requested, config = request(function_spec), configuration()
    output = tmp_path / "artifact"
    output.mkdir()
    (output / "keep").write_text("original")
    with pytest.raises(ExportError):
        export_artifact(
            requested, result_for(requested), config, candidate_id="measured-1", output=output
        )
    assert (output / "keep").read_text() == "original"


def test_restrictive_input_schema_requires_explicit_exemplar_opt_in(tmp_path, function_spec):
    from seldon_compiler.contracts import FunctionSpec

    spec = FunctionSpec.model_validate(
        {
            **function_spec.model_dump(),
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        }
    )
    requested, config = request(spec), configuration()
    result = result_for(requested)
    with pytest.raises(ExportError, match="artifact_examples_require_opt_in"):
        export_artifact(
            requested, result, config, candidate_id="measured-1", output=tmp_path / "without"
        )
    assert not (tmp_path / "without").exists()
    export_artifact(
        requested,
        result,
        config,
        candidate_id="measured-1",
        output=tmp_path / "with",
        include_examples=True,
    )
    artifact = Artifact((tmp_path / "with/manifest.json").read_bytes())
    assert artifact.manifest.spec.inputs == spec.inputs


def test_marked_credential_in_required_prompt_is_not_exportable(
    tmp_path, function_spec, monkeypatch
):
    from seldon_compiler.contracts import FunctionSpec
    from seldon_compiler.local_models import SecretReference

    secret = 'synthetic-credential"with\\escaping'
    monkeypatch.setenv("CUSTOMER_KEY", secret)
    value = function_spec.model_dump()
    value["calls"][0]["messages"][0]["content"] += " " + secret
    requested = request(FunctionSpec.model_validate(value))
    config = configuration()
    config = config.model_copy(
        update={
            "models": tuple(
                m.model_copy(update={"credential": SecretReference(env="CUSTOMER_KEY")})
                for m in config.models
            )
        }
    )
    with pytest.raises(ExportError, match="credential_in_data"):
        export_artifact(
            requested,
            result_for(requested),
            config,
            candidate_id="measured-1",
            output=tmp_path / "artifact",
        )
    assert not (tmp_path / "artifact").exists()


def test_another_exporter_claiming_empty_destination_is_never_replaced(
    tmp_path, function_spec, monkeypatch
):
    from pathlib import Path

    requested, config = request(function_spec), configuration()
    output = tmp_path / "artifact"
    original_rename, original_mkdir = Path.rename, Path.mkdir
    claimed = []

    def competitor_claims():
        original_mkdir(output, mode=0o700)
        claimed.append(output.stat().st_ino)

    def rename(source, target):
        if Path(target) == output:
            competitor_claims()
        return original_rename(source, target)

    def mkdir(target, *args, **kwargs):
        if target == output:
            competitor_claims()
        return original_mkdir(target, *args, **kwargs)

    # Interleave a second owner's successful mkdir at either publication primitive.
    # A rename may replace its empty directory; an exclusive mkdir must lose safely.
    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(Path, "mkdir", mkdir)
    with pytest.raises(ExportError, match="artifact_output_must_be_new"):
        export_artifact(
            requested, result_for(requested), config, candidate_id="measured-1", output=output
        )
    assert claimed == [output.stat().st_ino]
    assert list(output.iterdir()) == []
