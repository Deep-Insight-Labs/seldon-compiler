"""Portable feedback fixtures shared by golden capture and public behavior tests."""

from seldon_compiler.contracts import FunctionSpec, Plan, Step, digest


def feedback_case(kind="legacy"):
    spec = FunctionSpec(
        calls=[
            {
                "id": "classify",
                "model": "reference",
                "messages": [{"role": "user", "content": "Classify"}],
            }
        ],
        inputs={"text": "sample"},
        output_schema={"type": "object"},
        evaluation={"instructions": "Classify", "metric": "binary_f1", "positive_label": True},
    )
    parent = Plan(
        version="function-plan-v2",
        fallback=True,
        steps=[Step(id="answer", op="llm", call="classify", model="candidate")],
    )
    rows = [{"input": i, "expected": i < 12, "role": "training"} for i in range(24)]
    rows.append({"input": "HELD_OUT_SECRET", "expected": True, "role": "development"})
    observations = [
        {"input": digest(row["input"]), "prediction": False, "passed": False} for row in rows
    ]
    result = dict(
        spec=spec,
        parent=parent,
        rows=rows,
        observations=observations,
        models=["candidate", "reference"],
        objective="quality",
    )
    if kind != "legacy":
        result["reference_syntax"] = True
    if kind in {"guided", "primitive", "native"}:
        result["constraint_guided"] = {
            "target": {"constraints": [{"metric": "precision", "limit_kind": "minimum"}]}
        }
    if kind in {"primitive", "native"}:
        result["feedback_scope"] = "instructions-or-primitive-v1"
        result["primitives"] = [
            {"kind": "choice", "model": "custom-choice", "qualified_pin": "fixture-revision"}
        ]
    if kind == "native":
        result.update(
            effective_native_edits=True, component_registry_version="semantic-components-v4"
        )
    return result


def instruction_child(parent, text="Use the stated classification rules."):
    return parent.model_copy(
        update={
            "steps": [
                parent.steps[0].model_copy(
                    update={"instruction_mode": "append_instruction", "prompt": text}
                )
            ]
        }
    )
