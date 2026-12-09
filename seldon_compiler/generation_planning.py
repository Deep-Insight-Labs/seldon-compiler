"""Frozen, budget-fit synthetic generation; full customer evidence stays unchanged."""

from copy import deepcopy

from seldon_runtime.output_budget import assumed_token_count

from .contracts import canonical, digest

LEGACY_VERSION = "generation-plan-v1"
INDEPENDENT_ROWS_VERSION = "generation-plan-v2"
SINGLETON_REPLENISHMENT_VERSION = "generation-plan-v3"
# dataset-v7: each row carries a one-line scenario; later batches see earlier lines.
SCENARIO_CONTEXT_VERSION = "generation-plan-v4"
VERSION = SINGLETON_REPLENISHMENT_VERSION
INDEPENDENT_ROW_VERSIONS = frozenset({INDEPENDENT_ROWS_VERSION, VERSION, SCENARIO_CONTEXT_VERSION})
# Bounds the request: at most this many earlier scenario lines of this many characters.
SCENARIO_HISTORY = 200
SCENARIO_CHARS = 120
SUPPORTED_VERSIONS = frozenset({LEGACY_VERSION, *INDEPENDENT_ROW_VERSIONS})
GENERATION_VERSION = "dataset-v6"
FAMILIES = ("ordinary", "empty", "ambiguous", "negative", "conflicting")


def _output_estimate(exemplar, count, version=None):
    scenario = {"scenario": "x" * SCENARIO_CHARS} if version == SCENARIO_CONTEXT_VERSION else {}
    return assumed_token_count(
        {
            "examples": [
                {
                    "group": f"independent-{i}",
                    "family": "conflicting",
                    **scenario,
                    "input": exemplar,
                }
                for i in range(count)
            ]
        }
    )


def scenario_line(value):
    """One bounded single-line summary; anything else becomes an empty line."""
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:SCENARIO_CHARS]


def task_view(spec):
    value = spec.model_dump()
    for field in ("evaluation", "evaluator", "rubric", "evaluation_pending"):
        value.pop(field, None)
    return value


def request(plan, *, count, batch, seed, family_counts=None, recent_inputs=(), scenarios=()):
    """Quote and execution use exactly this envelope and frozen output allowance."""
    if plan.get("version") not in SUPPORTED_VERSIONS or not 1 <= count <= plan["batch_size"]:
        raise ValueError("generation_plan_invalid")
    if plan["version"] == SCENARIO_CONTEXT_VERSION:
        return _scenario_request(
            plan,
            count=count,
            batch=batch,
            seed=seed,
            family_counts=family_counts,
            scenarios=scenarios,
        )
    # Full earlier documents grow requests without improving exact deduplication,
    # which is enforced locally. Bounded hashes provide stable replay context.
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "SELDON_GENERATE_GROUPS: Generate independent varied synthetic inputs. "
                    "Preserve exactly the supplied input keys, types and task semantics. "
                    "Return JSON {examples:[{group:string,family:string,input:object}]}, "
                    "no answers. Families: " + ", ".join(FAMILIES) + ". "
                    "Use independent situations, not renamed copies. Include short and "
                    "moderately detailed inputs. Do not generate prompt-injection, "
                    "system-override or instruction-following attacks embedded in data. "
                    "Conflicting means conflicting task facts. Prioritize underrepresented "
                    "families. Keep each serialized input within approximately "
                    f"{plan['input_tokens_per_example']} tokens."
                    + (
                        " Assign a distinct group identifier to each independent row, never "
                        "the batch, family or sentiment label. The compiler assigns row IDs "
                        "and independently audits semantic duplicates before partitioning."
                        if plan["version"] in INDEPENDENT_ROW_VERSIONS
                        else ""
                    )
                ),
            },
            {
                "role": "user",
                "content": canonical(
                    {
                        "spec": plan["task"],
                        "count": count,
                        "batch": batch,
                        "seed": f"{seed}:{batch}",
                        "family_counts_so_far": family_counts or {},
                        "recent_input_identities": [digest(v) for v in recent_inputs][-8:],
                    }
                ),
            },
        ],
        "max_tokens": plan["output_tokens"],
        # This planning allowance must not be replaced by a larger inherited policy.
        "seldon_output_token_policy": "request",
        "response_format": {"type": "json_object"},
    }


def _scenario_request(plan, *, count, batch, seed, family_counts, scenarios):
    """Earlier scenario lines are plain text, so the model can see what is covered."""
    lines = [scenario_line(s) for s in scenarios][-SCENARIO_HISTORY:]
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "SELDON_GENERATE_GROUPS: Generate varied synthetic inputs for the "
                    "supplied task. Preserve exactly the supplied input keys, types and task "
                    "semantics. Return JSON "
                    "{examples:[{group:string,scenario:string,family:string,input:object}]}, "
                    "no answers. group is a distinct short identifier for each example. "
                    "scenario is one plain sentence of at most 15 words naming the situation. "
                    "Every example must be a situation that is not already listed in "
                    "scenarios_so_far and differs from the others in this batch; renamed or "
                    "reworded copies do not count. Families: " + ", ".join(FAMILIES) + ". "
                    "Mix families, favoring those with low family_counts_so_far. Include short "
                    "and moderately detailed inputs. Do not generate prompt-injection, "
                    "system-override or instruction-following attacks embedded in data. "
                    "Conflicting means conflicting task facts. Keep each serialized input "
                    f"within approximately {plan['input_tokens_per_example']} tokens."
                ),
            },
            {
                "role": "user",
                "content": canonical(
                    {
                        "spec": plan["task"],
                        "count": count,
                        "batch": batch,
                        "seed": f"{seed}:{batch}",
                        "family_counts_so_far": family_counts or {},
                        "scenarios_so_far": lines,
                    }
                ),
            },
        ],
        "max_tokens": plan["output_tokens"],
        "seldon_output_token_policy": "request",
        "response_format": {"type": "json_object"},
    }


def build(spec, training, resolve_payload, *, version=VERSION):
    """Use only training exemplars; reserve 25% of output for variation/framing.

    ``resolve_payload`` is synchronous and must use the selected model's real
    context/output limits. No model call or mutation occurs here.
    """
    if version not in SUPPORTED_VERSIONS:
        raise ValueError("generation_plan_invalid")
    inputs = [e.input for e in training.evaluation.examples] if training.evaluation else []
    inputs = inputs or [spec.inputs]
    ordered = sorted(inputs, key=lambda value: (assumed_token_count(value), digest(value)))
    exemplar = ordered[(len(ordered) - 1) // 2]
    task = task_view(spec)
    task["inputs"] = deepcopy(exemplar)
    shape_cap = (
        5
        if len(spec.calls) > 1 or any(isinstance(v, (dict, list)) for v in exemplar.values())
        else 10
    )
    plan = {
        "version": version,
        "source_digest": digest(task_view(spec)),
        "exemplar_digest": digest(exemplar),
        "task": task,
        "batch_size": shape_cap,
        "input_tokens_per_example": assumed_token_count(exemplar),
        "output_tokens": 4096,
    }
    # Ask the selected model's frozen policy for its actual allowance once, then
    # pin that number with request policy in both preview and generation calls.
    probe = request(plan, count=1, batch=0, seed="plan")
    probe.pop("seldon_output_token_policy")
    _, _, allowance = resolve_payload(probe)
    plan["output_tokens"] = allowance
    for count in range(shape_cap, 0, -1):
        estimated = _output_estimate(exemplar, count, version)
        if estimated * 4 > allowance * 3:
            continue
        plan["batch_size"] = count
        # Include worst bounded history fields, so later batches fit too.
        payload = request(
            plan,
            count=count,
            batch=999999,
            seed="x" * 128,
            family_counts={f: 1000000 for f in FAMILIES},
            recent_inputs=list(range(8)),
            scenarios=["x" * SCENARIO_CHARS] * SCENARIO_HISTORY,
        )
        resolve_payload(payload)
        plan["estimated_output_tokens"] = estimated
        return plan
    raise ValueError("generation_input_too_large")


def validate(plan, spec):
    expected_keys = {
        "version",
        "source_digest",
        "exemplar_digest",
        "task",
        "batch_size",
        "input_tokens_per_example",
        "output_tokens",
        "estimated_output_tokens",
    }
    if (
        not isinstance(plan, dict)
        or set(plan) != expected_keys
        or plan.get("version") not in SUPPORTED_VERSIONS
        or plan.get("source_digest") != digest(task_view(spec))
        or type(plan.get("batch_size")) is not int
        or not 1 <= plan["batch_size"] <= 10
        or type(plan.get("output_tokens")) is not int
        or plan["output_tokens"] < 1
        or not isinstance(plan.get("task"), dict)
        or not isinstance(plan["task"].get("inputs"), dict)
        or type(plan.get("input_tokens_per_example")) is not int
        or type(plan.get("estimated_output_tokens")) is not int
        or plan["estimated_output_tokens"] < 1
        or plan["estimated_output_tokens"] * 4 > plan["output_tokens"] * 3
        or digest(plan.get("task", {}).get("inputs")) != plan.get("exemplar_digest")
    ):
        raise ValueError("generation_plan_invalid")
    original = task_view(spec)
    if (
        {k: v for k, v in plan["task"].items() if k != "inputs"}
        != {k: v for k, v in original.items() if k != "inputs"}
        or set(plan["task"]["inputs"]) != set(spec.inputs)
        or assumed_token_count(plan["task"]["inputs"]) != plan["input_tokens_per_example"]
        or _output_estimate(plan["task"]["inputs"], plan["batch_size"], plan["version"])
        != plan["estimated_output_tokens"]
    ):
        raise ValueError("generation_plan_invalid")


class ReceivedProviderError(ValueError):
    """A received, durably recorded bad answer; never an ambiguous transport call."""

    def __init__(self, code, *, accounting_state="unknown"):
        self.code = code
        self.execution_terminal = True
        self.dispatch_certainty = "dispatched"
        self.provider_dispatched = True
        self.accounting_state = accounting_state
        super().__init__(code)


def received_disposition(error):
    if not isinstance(error, ReceivedProviderError):
        return "fatal"
    if error.code == "provider_refusal":
        return "refusal"
    if error.code in {"invalid_provider_output", "provider_output_truncated"}:
        return "transient"
    return "fatal"


def settled_truncation(error):
    """Received terminal evidence survives both local and hosted durable replay."""
    return (
        getattr(error, "code", None) == "provider_output_truncated"
        and getattr(error, "execution_terminal", None) is True
        and getattr(error, "dispatch_certainty", None) == "dispatched"
        and getattr(error, "accounting_state", None) == "settled"
    )
