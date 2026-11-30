"""Quality authority differs; coverage, financial and serving gates do not."""

from .search import meets_slo, qualify


def reference_acceptable(measurement, policy, *, independent):
    return (
        measurement.samples > 0
        and not measurement.failures
        and (
            independent
            or (measurement.quality >= policy.quality and not measurement.critical_failures)
        )
    )


def final_acceptable(candidate, reference, repeated_reference, timings, policy, *, independent):
    return (
        reference_acceptable(repeated_reference, policy, independent=independent)
        and qualify(candidate, reference, policy)
        and all(meets_slo(c, r, policy) for c, r in timings)
    )


def evaluation_exclusions(spec, existing):
    """User corrections are calibration evidence, never fresh qualification rows."""
    return [
        *existing,
        *(
            {"input": example.input, "group": f"evaluation:{index}"}
            for index, example in enumerate(spec.evaluation.examples if spec.evaluation else [])
        ),
    ]


def ensure_evaluation_isolation(rows, excluded, exposed_identities):
    """Controlled execution must honor the same exact exposure boundary as native generation."""
    from .generation import input_identity

    identities = {input_identity(row["input"]) for row in excluded} | set(exposed_identities)
    if any(input_identity(row["input"]) in identities for row in rows):
        raise ValueError("insufficient_evidence")
