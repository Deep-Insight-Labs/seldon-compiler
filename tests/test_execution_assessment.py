"""Execution evidence survives unresolved judgment without inventing scores or money."""

import asyncio
from types import SimpleNamespace

import pytest
from seldon_runtime.deadline import AdmissionFailure
from seldon_runtime.executor import Execution
from seldon_runtime.provider_error import ProviderError

from seldon_compiler.assessment import ExecutionFailure, cause_code, failure_details
from seldon_compiler.contracts import EvaluationFunction
from seldon_compiler.execution_assessment import (
    assess_execution,
    execution_cost_evidence,
)


@pytest.fixture
def labeled_case():
    evaluation = EvaluationFunction(
        instructions="Estimate", metric="within_tolerance", absolute_tolerance=0.5
    )

    async def forbidden(*args):
        raise AssertionError("labeled assessment called judge")

    return SimpleNamespace(
        spec=SimpleNamespace(evaluation=evaluation), score_result=forbidden
    ), {
        "task_metrics": True,
        "example": {
            "input": {"text": "case"},
            "expected": 3,
            "labeled": True,
            "role": "development",
        },
    }


@pytest.mark.parametrize(
    "semantics,expected",
    [("evaluation-semantics-v2", 1.0), ("evaluation-semantics-v3", 1.0)],
)
def test_labeled_verdict_keeps_frozen_metric_semantics_without_judge(
    labeled_case, semantics, expected
):
    scorer, payload = labeled_case
    result = asyncio.run(
        assess_execution(
            scorer, Execution(3.4, 1, 7), None, {**payload, "semantics": semantics}
        )
    )
    assert result["score"] == expected
    assert result["cost"] is None and result["judge_costs"] == []
    assert result["assessment_error"] is None


def test_explicit_verdict_adapter_is_only_called_for_supported_labeled_semantics(
    labeled_case,
):
    scorer, payload = labeled_case
    calls = []

    def verdict(inputs, output):
        calls.append((inputs, output))
        return False, {}

    result = asyncio.run(
        assess_execution(
            scorer,
            Execution(3.4, 1, 7),
            None,
            {**payload, "semantics": "evaluation-semantics-v3"},
            verdict=verdict,
        )
    )
    assert result["score"] == 0.0 and calls == [(payload["example"]["input"], 3.4)]
    # Legacy task-evaluation-v1 supports exact/binary metrics, not numeric tolerance.
    scorer.spec.evaluation = EvaluationFunction(
        instructions="Classify", metric="binary_f1", positive_label=3
    )
    legacy = asyncio.run(
        assess_execution(scorer, Execution(3.4, 1, 7), None, payload, verdict=verdict)
    )
    assert legacy["score"] == 0.0 and len(calls) == 1


@pytest.mark.parametrize(
    "error,code",
    [
        (ValueError("evaluation_unresolved"), "evaluation_unresolved"),
        (TimeoutError("private endpoint details"), "execution_failed"),
        (
            ProviderError(503, "upstream_error", "safe", category="unavailable"),
            "upstream_unavailable",
        ),
    ],
)
def test_report_judge_failure_keeps_execution_and_cost_unknown(error, code):
    async def score_result(*args):
        raise error

    scorer = SimpleNamespace(
        independent=True, score_result=score_result, costs=[None], latencies=[2.0]
    )
    execution = Execution({"answer": "retained"}, 1, 10, fallback_used=True)
    payload = {"example": {"input": {}}, "reference": False, "expected": None}
    result = asyncio.run(
        assess_execution(scorer, execution, None, payload, report_mode=True)
    )
    assert result["outcome"] == "answered" and result["score"] is None
    assert result["execution"]["output"] == execution.output
    assert result["execution"]["fallback_used"] is True
    assert result["cost"] is None and result["judge_costs"] == [None]
    assert result["assessment_error"] == code
    with pytest.raises(type(error)):
        asyncio.run(assess_execution(scorer, execution, None, payload))


def test_judge_admission_failure_never_becomes_an_unresolved_score():
    async def score_result(*args):
        raise AdmissionFailure({"gate": "provider", "outcome": "saturated"})

    scorer = SimpleNamespace(independent=True, score_result=score_result)
    with pytest.raises(AdmissionFailure):
        asyncio.run(
            assess_execution(
                scorer,
                Execution({}, 1, 10),
                0.1,
                {"example": {"input": {}}, "reference": False, "expected": None},
                report_mode=True,
            )
        )


def test_attempt_accounting_never_turns_unknown_exposure_into_observed_money():
    execution = Execution(
        {},
        1,
        10,
        attempt_accounting={
            "known_usd": 0.5,
            "unknown_upper_usd": 0.2,
            "complete": False,
        },
    )
    assert execution_cost_evidence(execution, 0.7) == {
        "cost": None,
        "attempt_usd": 0.5,
        "attempt_upper_usd": 0.2,
        "attempt_accounting_complete": False,
    }
    assert execution_cost_evidence(Execution({}, 1, 10), None) == {"cost": None}


def test_failure_classifier_retains_stable_codes_and_sanitizes_private_message():
    assert failure_details(ValueError("https://private.host/token=secret")) == {
        "outcome": "failed",
        "code": "execution_failed",
        "cause_code": "ValueError",
    }
    assert cause_code(ExecutionFailure("failed", "execution_failed")) is None
    error = ProviderError(
        403, "upstream_error", "safe", category="access", upstream_status=403
    )
    assert failure_details(error)["code"] == "provider_access"
    assert failure_details(error)["accounting_state"] == "unknown"


@pytest.mark.parametrize("error_kind", ["state", "provider"])
def test_explicit_local_terminal_errors_cannot_become_unresolved_judgments(error_kind):
    from seldon_compiler.local_provider import ProviderCallError
    from seldon_compiler.local_state import LocalStateError

    error = (
        LocalStateError("unresolved_attempt")
        if error_kind == "state"
        else ProviderCallError("provider_transport_failed", dispatched=None)
    )

    async def score_result(*args):
        raise error

    scorer = SimpleNamespace(
        independent=True, score_result=score_result, costs=[], latencies=[]
    )
    with pytest.raises(type(error)):
        asyncio.run(
            assess_execution(
                scorer,
                Execution({}, 1, 10),
                None,
                {"example": {"input": {}}, "reference": False, "expected": None},
                report_mode=True,
                terminal_exceptions=(LocalStateError, ProviderCallError),
            )
        )


@pytest.mark.parametrize(
    "evidence,certainty,accounting",
    [
        # A read timeout after the request was written: the provider may bill it.
        (
            {
                "attempts": [{"code": "read_timeout", "transmission": "sent"}],
                "transmission": "sent",
                "no_send_proof": False,
            },
            "dispatched",
            "unknown",
        ),
        # Proven unsent (connect timeout before any byte): safe to release.
        (
            {"attempts": [{"code": "connect_timeout"}], "no_send_proof": True},
            "not_dispatched",
            "not_dispatched",
        ),
        # No proof either way stays unknown, never not_dispatched.
        (
            {"attempts": [{"code": "connect_error"}], "no_send_proof": False},
            "unknown",
            "unknown",
        ),
    ],
)
def test_sent_timeouts_are_never_accounted_as_not_dispatched(
    evidence, certainty, accounting
):
    # Duplicate-audit follow-up (FINDINGS): a sent timeout was once reported as
    # not_dispatched. Review gap closure E11 pins the corrected classification.
    error = ProviderError(
        504,
        "upstream_timeout",
        "safe",
        category="unavailable",
        transport_evidence=evidence,
    )
    details = failure_details(error)
    assert details["dispatch_certainty"] == certainty
    assert details["accounting_state"] == accounting


def test_provably_unsent_deadline_cutoff_is_a_stable_not_measured_code():
    # Review gap closure F1: pre-dispatch fences near the run deadline prove the
    # request was never sent. Reports must leave such inputs out of the measured
    # denominator instead of counting them as unknown dispatch.
    from seldon_compiler.report_metrics import NOT_MEASURED

    details = failure_details(ValueError("run_deadline_unsent"))
    assert details["code"] == "run_deadline_unsent"
    assert "run_deadline_unsent" in NOT_MEASURED
    # The ambiguous post-execution fence keeps its conservative meaning.
    assert failure_details(ValueError("run_lease_lost"))["code"] == "run_lease_lost"
    assert "run_lease_lost" not in NOT_MEASURED
