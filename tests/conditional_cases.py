"""Typed production-family fixture for portable conditional search."""

from seldon_compiler.contracts import FunctionSpec, Plan, Step


def conditional_case():
    schema = {"type": "object", "properties": {"label": {"type": "boolean"}}, "required": ["label"]}
    spec = FunctionSpec(
        calls=[
            {
                "id": "classify",
                "model": "reference",
                "messages": [{"role": "user", "content": "Classify"}],
            }
        ],
        inputs={"flag": True},
        output_schema=schema,
    )
    plans = [
        Plan(
            steps=[Step(id="answer", op="llm", model=model, call="classify", output_schema=schema)]
        )
        for model in ("cheap", "medium", "strong")
    ]
    training = [{"input": {"flag": flag}, "role": "training"} for flag in (True, False)]
    observations = {
        plan.digest: [
            {"actual": {"label": True}, "quality": 0, "role": "training"},
            {"actual": {"label": False}, "quality": 1, "role": "training"},
        ]
        for plan in plans
    }
    return spec, plans, training, observations
