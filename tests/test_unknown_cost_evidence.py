"""An unpriced dispatched attempt has a known lower bound, never a free upper bound."""

from seldon_compiler.report_metrics import all_attempt_cost, attempt_cost_bounds


def test_incomplete_attempt_without_price_keeps_unknown_total():
    observation = {
        "elapsed_ms": 12,
        "cost": None,
        "attempt_usd": 0,
        "attempt_upper_usd": None,
        "attempt_accounting_complete": False,
    }
    assert attempt_cost_bounds([observation]) == (0, None, True)
    assert all_attempt_cost([observation]) == (None, True)


def test_known_settlement_lower_bound_is_retained_with_unpriced_sibling():
    observation = {
        "elapsed_ms": 12,
        "cost": None,
        "attempt_usd": 0.2,
        "attempt_upper_usd": None,
        "attempt_accounting_complete": False,
    }
    assert attempt_cost_bounds([observation]) == (0.2, None, True)
    bounded = {**observation, "attempt_upper_usd": 0.3}
    assert attempt_cost_bounds([bounded]) == (0.2, 0.5, True)
