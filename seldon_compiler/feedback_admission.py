"""Measured-cost admission and frozen feedback spend ceilings.

Per-call reservations enforce the budget; these helpers only bound whether the
next feedback step should start. Unknown measured cost retains the static bound.
"""

from __future__ import annotations

import math
from decimal import Decimal

from .planning import money_value

# Checkpoint key for the frozen baseline and ceiling (replays read the same values).
CHECKPOINT = "feedback_admission:v1"


def measured_bound_usd(unit_cost, calls, original_calls, size, judge_cost=0):
    """Feedback admission bound for one program over ``size`` rows.

    2x the reference's measured per-row cost, scaled by the program's provider
    calls per original call, plus judging. ``None`` when the reference cost is
    unknown (the caller keeps the static bound); ``calls == 0`` (kernel-only
    programs) costs judging only. Applies to every plan version, including
    conditional ones, which the static path prices at their widest route.
    """
    if unit_cost is None or not math.isfinite(unit_cost):
        return None
    if calls == 0:
        return Decimal(str(judge_cost)) * size
    scale = Decimal(max(1.0, calls / max(1, original_calls)))
    return money_value(Decimal(str(unit_cost)) * 2 * scale * size + Decimal(str(judge_cost)) * size)


def admitted_usd(measured, static):
    """Never above the static bound; the static bound when measured is unknown."""
    if measured is None:
        return static
    if static is not None and static < measured:
        return static
    return measured


def ceiling_usd(cap, fraction) -> Decimal:
    return Decimal(str(cap)) * Decimal(str(fraction))


def ceiling_reached(spent_usd, baseline_usd, ceiling) -> bool:
    """Stop rule on settled spend since feedback started; pending holds do not count.

    A hold-based rule would refuse every step: the proposal call alone reserves
    its static worst case (about $1.6) against a few cents actually charged.
    """
    used = Decimal(str(spent_usd)) - Decimal(str(baseline_usd))
    return used >= Decimal(str(ceiling))


def baseline_record(pricing, spent_usd, cap, fraction) -> dict:
    """The checkpointed state frozen when feedback starts."""
    return {
        "pricing": pricing,
        "baseline_usd": str(Decimal(str(spent_usd))),
        "ceiling_usd": str(ceiling_usd(cap, fraction)),
    }
