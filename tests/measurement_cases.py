"""Runtime-result fixtures for the shared production measurement phase."""

from seldon_runtime.executor import Execution

from seldon_compiler.assessment import ExecutionFailure, Scorer
from seldon_compiler.contracts import FunctionSpec
from seldon_compiler.search import candidates
from seldon_compiler.selection import SelectionContext


def measurement_case(kind="complete"):
    spec = FunctionSpec(
        calls=[
            {
                "id": "classify",
                "model": "reference",
                "messages": [{"role": "user", "content": "Classify"}],
            }
        ],
        inputs={"text": "sample"},
        output_schema={
            "type": "object",
            "properties": {"answer": {"type": "boolean"}},
            "required": ["answer"],
        },
        evaluation={
            "instructions": "Classify",
            "metric": "binary_f1",
            "positive_label": True,
            "prediction_path": "/answer",
        },
    )
    reference, plan = candidates(spec, ["candidate"])
    rows = [
        {
            "input": {"text": f"case {i}"},
            "group": f"group-{i}",
            "family": "ordinary",
            "expected": i % 2 == 0,
            "labeled": True,
            "role": "training",
            "critical": i == 1,
        }
        for i in range(6)
    ]
    scorer = Scorer(spec, workload_fidelity=True, semantics="evaluation-semantics-v3")

    async def one(program, example, phase, capacity_stop=None, *, score=True, terminal_jobs=None):
        index = int(example["input"]["text"].split()[-1])
        if kind == "failed" and index == 1:
            raise ExecutionFailure("failed", "output_schema", observed_ms=90, charge=0.03)
        if kind == "cutoff" and index == 1:
            raise ValueError("budget_exhausted")
        accounting = (
            {"known_usd": 0.01, "unknown_upper_usd": 0.1, "complete": False}
            if kind == "unknown" and index == 1
            else None
        )
        return Execution(
            output={"answer": index % 2 == 0 if index != 3 else True},
            calls=1,
            elapsed_ms=10 + index,
            fallback_used=index == 4,
            timing_available=not (kind == "replayed" and index == 1),
            attempt_accounting=accounting,
        ), 0.01

    return dict(
        spec=spec,
        reference=reference,
        plan=plan,
        rows=rows,
        scorer=scorer,
        one=one,
        selection_context=SelectionContext(evaluation=spec.evaluation, seed="7"),
    )
