"""Frozen best-effort execution proofs; labeled quality evidence is unaffected."""

POLICY = "best-effort-v1"


def validate_policy(value):
    if value is not None and value != POLICY:
        raise ValueError("task_proof_policy_unsupported")
    return value


def effective_policy(value, sizes, *, labeled):
    value = validate_policy(value)
    return (
        value
        if labeled
        and list(sizes[:4]) == [0, 0, 0, 0]
        and len(sizes) == 5
        and sizes[4] in {4, 16, 80}
        else None
    )


def adjust_sizes(sizes, retained, *, policy):
    policy = validate_policy(policy)
    result = list(sizes)
    if policy is None:
        return result
    if (
        effective_policy(policy, result, labeled=True) is None
        or type(retained) is not int
        or not 0 < retained <= result[4]
    ):
        raise ValueError("task_proof_invalid")
    result[4] = retained
    return result


def summary(target, retained, *, stop_reason):
    if (
        type(target) is not int
        or target <= 0
        or type(retained) is not int
        or not 0 <= retained <= target
        or not isinstance(stop_reason, str)
        or not stop_reason
    ):
        raise ValueError("task_proof_invalid")
    return {
        "policy": POLICY,
        "target_rows": target,
        "retained_rows": retained,
        "shortfall": target - retained,
        "target_met": retained == target,
        "stop_reason": stop_reason,
    }
