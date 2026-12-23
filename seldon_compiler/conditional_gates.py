"""Error-separating, cross-fitted routing gates simulated offline (sections 4.2-4.4, 4.6).

Gates are fitted on training rows only, from observations that both route models
already produced in the same measurement phase, so screening makes no provider
call (B01). Development and confirmation never reach this module (Q01).
"""

from __future__ import annotations

import math
from decimal import Decimal
from itertools import pairwise

from .contracts import digest
from .feature_catalog import build_catalog
from .task_metrics import (
    _failure_stats,
    _objective_from_flat,
    _row_stats,
    pointer_value,
    project_prediction,
    project_prediction_v2,
)

MIN_JOINT_ROWS = 16
MIN_ROUTE_ROWS = 5
MIN_ROUTE_GROUPS = 5
MIN_ROUTE_WEIGHT_SHARE = 0.05
MIN_DISAGREEMENT = 5
MAX_THRESHOLDS = 16
FOLDS = 4


class RowEvidence:
    """Per-row additive statistics and verdicts for one baseline on training."""

    def __init__(self, stats, verdicts, outputs):
        self.stats, self.verdicts, self.outputs = stats, verdicts, outputs


def baseline_evidence(evaluation, rows, observations, *, v2, semantics=None):
    """Map labeled training rows to stats; absent labels/answers are not errors."""
    by_input = {o["input"]: o for o in observations if "elapsed_ms" in o and "prediction" in o}
    stats, verdicts, outputs = {}, {}, {}
    for row in rows:
        if row.get("role", "training") != "training" or "expected" not in row:
            continue
        key = digest(row["input"])
        observation = by_input.get(key)
        if observation is None:
            continue
        weight, value = row.get("weight", 1), row.get("value")
        try:
            projected = (
                project_prediction_v2(evaluation, observation["prediction"])
                if v2
                else project_prediction(evaluation, observation["prediction"])
            )
            row_stats, verdict, _ = _row_stats(
                evaluation, projected, row["expected"], weight, value, v2=v2, semantics=semantics
            )
        except (ValueError, TypeError, ArithmeticError):
            row_stats = _failure_stats(evaluation, row["expected"], weight, value, v2=v2)
            verdict = False
        stats[key] = {k: float(v) for k, v in row_stats.items()}
        verdicts[key] = bool(verdict)
        outputs[key] = observation["prediction"]
    return RowEvidence(stats, verdicts, outputs)


def _sum(stats_list):
    total = {}
    for stats in stats_list:
        for key, value in stats.items():
            total[key] = total.get(key, 0.0) + value
    return total


def _utility(evaluation, stats_list, classes=None):
    return _objective_from_flat(evaluation, _sum(stats_list), classes)


def _fold(seed, group):
    return int(digest({"seed": str(seed), "fold": str(group)})[:8], 16) % FOLDS


def _support(rows, routes):
    """Rows, groups and weight share on each side of a split (Q02)."""
    total = sum(float(r.get("weight", 1)) for r in rows) or 1.0
    result = {}
    for side in (True, False):
        chosen = [r for r, route in zip(rows, routes, strict=True) if route is side]
        result["strong" if side else "cheap"] = {
            "rows": len(chosen),
            "groups": len({r.get("group") for r in chosen}),
            "weight": sum(float(r.get("weight", 1)) for r in chosen) / total,
        }
    return result


def supported(support):
    return all(
        side["rows"] >= MIN_ROUTE_ROWS
        and side["groups"] >= MIN_ROUTE_GROUPS
        and side["weight"] >= MIN_ROUTE_WEIGHT_SHARE
        for side in support.values()
    )


class Simulator:
    """Joint training rows of a cheap and strong route, with offline objectives."""

    def __init__(self, evaluation, rows, cheap, strong, *, classes=None):
        keys = [digest(r["input"]) for r in rows]
        joint = [
            (row, key)
            for row, key in zip(rows, keys, strict=True)
            if key in cheap.stats and key in strong.stats
        ]
        self.evaluation, self.classes = evaluation, classes
        self.rows = [row for row, _ in joint]
        self.keys = [key for _, key in joint]
        self.cheap, self.strong = cheap, strong

    def utility(self, routes, indices=None):
        indices = range(len(self.rows)) if indices is None else indices
        return _utility(
            self.evaluation,
            [(self.strong if routes[i] else self.cheap).stats[self.keys[i]] for i in indices],
            self.classes,
        )

    def baseline(self, side, indices=None):
        source = self.strong if side == "strong" else self.cheap
        indices = range(len(self.rows)) if indices is None else indices
        return _utility(
            self.evaluation, [source.stats[self.keys[i]] for i in indices], self.classes
        )

    def mixture(self, rate, indices=None):
        indices = list(range(len(self.rows)) if indices is None else indices)
        combined = []
        for i in indices:
            mixed = {}
            for source, share in ((self.strong, rate), (self.cheap, 1 - rate)):
                for key, value in source.stats[self.keys[i]].items():
                    mixed[key] = mixed.get(key, 0.0) + share * value
            combined.append(mixed)
        return _utility(self.evaluation, combined, self.classes)

    def benefit(self, i):
        return int(self.strong.verdicts[self.keys[i]]) - int(self.cheap.verdicts[self.keys[i]])


def _numeric_thresholds(values, benefits):
    """Midpoints only where adjacent value regions differ in escalation benefit."""
    regions = {}
    for value, benefit in zip(values, benefits, strict=True):
        regions.setdefault(value, []).append(benefit)
    ordered = sorted(regions)
    candidates = []
    for low, high in pairwise(ordered):
        left = sum(regions[low]) / len(regions[low])
        right = sum(regions[high]) / len(regions[high])
        if left != right:
            midpoint = (Decimal(str(low)) + Decimal(str(high))) / 2
            candidates.append(float(midpoint))
    if len(candidates) > MAX_THRESHOLDS:
        step = len(candidates) / MAX_THRESHOLDS
        candidates = [candidates[int(i * step)] for i in range(MAX_THRESHOLDS)]
    return candidates


def _route(atom, value):
    operator, target = atom["operator"], atom["value"]
    if operator == "eq":
        return value == target and type(value) is type(target)
    if operator == "in":
        return value in target
    if operator == "lt":
        return value < target
    if operator == "le":
        return value <= target
    if operator == "gt":
        return value > target
    return value >= target


def _atom_candidates(feature, values, benefits):
    if feature.kind == "number":
        thresholds = _numeric_thresholds(values, benefits)
        return [
            {"operator": operator, "value": threshold}
            for threshold in thresholds
            for operator in ("ge", "lt")
        ]
    if feature.kind == "boolean":
        return [{"operator": "eq", "value": True}, {"operator": "eq", "value": False}]
    if feature.kind == "category":
        return [{"operator": "in", "value": None}]  # fitted per fold
    return []


def _fit_set(values, benefits, indices):
    """Categories whose measured escalation benefit is positive, with >= 2 rows."""
    support, total = {}, {}
    for i in indices:
        support[values[i]] = support.get(values[i], 0) + 1
        total[values[i]] = total.get(values[i], 0) + benefits[i]
    chosen = sorted((v for v in support if support[v] >= 2 and total[v] > 0), key=lambda v: str(v))
    return chosen


def _materialize(atom, values, benefits, indices):
    if atom["operator"] == "in" and atom["value"] is None:
        chosen = _fit_set(values, benefits, indices)
        if not chosen:
            return None
        return (
            {"operator": "eq", "value": chosen[0]}
            if len(chosen) == 1
            else {
                "operator": "in",
                "value": chosen,
            }
        )
    return atom


def _cross_fitted(simulator, values, benefits, candidates, seed):
    """Fit the best candidate on other folds; route the held-out fold (Q08)."""
    n = len(simulator.rows)
    folds = [_fold(seed, row.get("group")) for row in simulator.rows]
    routes = [False] * n
    for fold in range(FOLDS):
        held = [i for i in range(n) if folds[i] == fold]
        train = [i for i in range(n) if folds[i] != fold]
        if not held:
            continue
        if not train:
            return None
        best, best_utility = None, None
        for candidate in candidates:
            atom = _materialize(candidate, values, benefits, train)
            if atom is None:
                continue
            fitted = [_route(atom, values[i]) for i in range(n)]
            utility = simulator.utility(fitted, train)
            if utility is not None and (best_utility is None or utility > best_utility):
                best, best_utility = atom, utility
        if best is None:
            return None
        for i in held:
            routes[i] = _route(best, values[i])
    return routes


NON_INFERIORITY = 0.02


def admissible(evidence, objective):
    """Objective-aware screening rule (the dev qualification rule is stricter).

    ``quality``: the routed objective beats cheap, strong and the route-rate
    mixture. ``cost``/``latency``: it beats cheap and the mixture and stays within
    the non-inferiority margin of strong while escalating only part of the rows.
    """
    utility = evidence["utility"]
    if utility is None:
        return False
    cheap, strong, mixture = (
        evidence["cheap_utility"],
        evidence["strong_utility"],
        evidence["mixture_utility"],
    )
    if objective == "quality":
        return evidence["benefit"] is not None and evidence["benefit"] > 0
    return (
        (cheap is None or utility > cheap)
        and (mixture is None or utility > mixture)
        and (strong is None or utility >= strong - NON_INFERIORITY)
        and evidence["escalation_rate"] < 1
    )


def _score(evidence):
    """Rank: gain over cheap and the mixture, then the lower escalation rate."""
    values = [v for v in (evidence["cheap_utility"], evidence["mixture_utility"]) if v is not None]
    return (evidence["utility"] or -math.inf) - (max(values) if values else 0)


def _evaluate_gate(simulator, routes, rows):
    support = _support(rows, routes)
    rate = sum(routes) / len(routes) if routes else 0.0
    utility = simulator.utility(routes)
    cheap, strong = simulator.baseline("cheap"), simulator.baseline("strong")
    mixture = simulator.mixture(rate)
    comparators = [u for u in (cheap, strong, mixture) if u is not None]
    benefit = utility - max(comparators) if utility is not None and comparators else None
    return {
        "support": support,
        "escalation_rate": rate,
        "utility": utility,
        "cheap_utility": cheap,
        "strong_utility": strong,
        "mixture_utility": mixture,
        "benefit": benefit,
    }


def fit_gates(
    evaluation,
    rows,
    feature_values,
    feature_list,
    simulator,
    *,
    seed,
    source_prefix,
    limit,
    objective="quality",
):
    """Admitted atomic gates over one value source, best cross-fitted benefit first."""
    admitted, rejected = [], []
    benefits = [simulator.benefit(i) for i in range(len(simulator.rows))]
    for feature in feature_list:
        values = feature_values[feature.pointer]
        candidates = _atom_candidates(feature, values, benefits)
        if not candidates:
            continue
        cross = _cross_fitted(simulator, values, benefits, candidates, seed)
        if cross is None:
            rejected.append({"pointer": feature.pointer, "reason": "no_cross_fitted_gate"})
            continue
        evidence = _evaluate_gate(simulator, cross, simulator.rows)
        if not admissible(evidence, objective):
            rejected.append(
                {"pointer": feature.pointer, "reason": "no_cross_fitted_benefit", **evidence}
            )
            continue
        # Final threshold or set fitted on every training row.
        full = list(range(len(simulator.rows)))
        best, best_utility = None, None
        for candidate in candidates:
            atom = _materialize(candidate, values, benefits, full)
            if atom is None:
                continue
            fitted = [_route(atom, values[i]) for i in full]
            if not supported(_support(simulator.rows, fitted)):
                continue
            utility = simulator.utility(fitted)
            if utility is not None and (best_utility is None or utility > best_utility):
                best, best_utility = atom, utility
        if best is None:
            rejected.append({"pointer": feature.pointer, "reason": "insufficient_route_support"})
            continue
        fitted = [_route(best, values[i]) for i in full]
        final = _evaluate_gate(simulator, fitted, simulator.rows)
        admitted.append(
            {
                "predicate": {
                    "operator": best["operator"],
                    "source": source_prefix + feature.pointer,
                    "value": best["value"],
                },
                "routes": fitted,
                "feature": feature.as_dict(),
                "cross_fitted": evidence,
                "training": final,
            }
        )
    admitted.sort(
        key=lambda g: (
            -_score(g["cross_fitted"]),
            g["training"]["escalation_rate"],
            digest(g["predicate"]),
        )
    )
    return admitted[:limit], rejected


def _output_features(spec, outputs, keys):
    """Declared enum/Boolean fields of a structured output (G05)."""
    from .feature_catalog import Feature

    schema = spec.output_schema or {}
    features, values = [], {}
    for name, field_schema in sorted((schema.get("properties") or {}).items()):
        pointer = "/" + name.replace("~", "~0").replace("/", "~1")
        if field_schema.get("enum"):
            kind = "category"
        elif field_schema.get("type") == "boolean":
            kind = "boolean"
        else:
            continue  # free text and model self-scores are never confidence
        column = [pointer_value(outputs[key], pointer, default=None) for key in keys]
        if any(v is None for v in column):
            continue
        values[pointer] = column
        features.append(
            Feature(
                pointer=pointer,
                kind=kind,
                provenance="declared",
                coverage=1.0,
                distinct=len({repr(v) for v in column}),
                weight=float(len(column)),
                groups=len(column),
                operators=("eq", "in"),
                values=tuple(column),
            )
        )
    return features, values


def choose_routes(evaluation, rows, baselines, *, classes=None):
    """G09: cheap = cheapest measured; strong = best training objective above it.

    ``baselines`` is ``[(plan, cost, RowEvidence)]`` sorted cheap first. A pairing
    is proposed only when the two models disagree on enough training rows.
    """
    if len(baselines) < 2:
        return None
    cheap = baselines[0]
    candidates = []
    for plan, cost, evidence in baselines[1:]:
        joint = [k for k in cheap[2].stats if k in evidence.stats]
        if len(joint) < MIN_JOINT_ROWS:
            continue
        disagreement = sum(cheap[2].verdicts[k] != evidence.verdicts[k] for k in joint)
        if disagreement < MIN_DISAGREEMENT:
            continue
        utility = _utility(evaluation, [evidence.stats[k] for k in joint], classes)
        candidates.append(
            (utility if utility is not None else -math.inf, -cost, plan, evidence, disagreement)
        )
    if not candidates:
        return None
    utility, _, plan, evidence, disagreement = max(
        candidates, key=lambda c: (c[0], c[1], c[2].digest)
    )
    return {
        "cheap": cheap,
        "strong": next(b for b in baselines if b[0].digest == plan.digest),
        "rationale": {
            "cheap": cheap[0].digest,
            "strong": plan.digest,
            "strong_training_utility": utility,
            "disagreements": disagreement,
            "rule": "best_training_objective_above_cheapest",
        },
    }


def generate(
    spec, rows, baselines, *, seed, classes=None, v2=False, excluded=(), objective="quality"
):
    """Return ``{"gates": [...], "catalog": ..., "pairing": ..., "rejected": [...]}``."""
    evaluation = spec.evaluation
    rows = [r for r in rows if r.get("role", "training") == "training" and "expected" in r]
    catalog = build_catalog(rows, spec.input_schema, excluded=excluded)
    result = {"gates": [], "catalog": catalog, "pairing": None, "rejected": []}
    pairing = choose_routes(evaluation, rows, baselines, classes=classes)
    if pairing is None:
        result["finding"] = "no_route_pairing"
        return result
    result["pairing"] = pairing["rationale"]
    simulator = Simulator(
        evaluation, rows, pairing["cheap"][2], pairing["strong"][2], classes=classes
    )
    if len(simulator.rows) < MIN_JOINT_ROWS:
        result["finding"] = "insufficient_joint_coverage"
        return result
    eligible = [f for f in catalog["features"] if f.kind != "rejected"]
    values = {
        f.pointer: [pointer_value(row["input"], f.pointer) for row in simulator.rows]
        for f in eligible
    }
    input_gates, rejected = fit_gates(
        evaluation,
        simulator.rows,
        values,
        eligible,
        simulator,
        seed=seed,
        source_prefix="input#",
        limit=3,
        objective=objective,
    )
    result["rejected"].extend(rejected)
    output_features, output_values = _output_features(
        spec, pairing["cheap"][2].outputs, simulator.keys
    )
    output_gates, rejected = fit_gates(
        evaluation,
        simulator.rows,
        output_values,
        output_features,
        simulator,
        seed=seed,
        source_prefix="cheap_result#",
        limit=3,
        objective=objective,
    )
    result["rejected"].extend(rejected)
    for gate in input_gates:
        gate["template"] = "input_route"
    for gate in output_gates:
        gate["template"] = "output_escalation"
    gates = [*input_gates, *output_gates]
    if len(input_gates) >= 2:
        # G04: a bounded ``any`` or ``all`` of two admitted atoms (one combination
        # level, two clauses), kept only when it beats both atoms on training.
        first, second = input_gates[:2]
        best = max(
            first["training"]["utility"] or -math.inf, second["training"]["utility"] or -math.inf
        )
        for operator, join in (("any", lambda a, b: a or b), ("all", lambda a, b: a and b)):
            routes = [join(a, b) for a, b in zip(first["routes"], second["routes"], strict=True)]
            combined = _evaluate_gate(simulator, routes, simulator.rows)
            if (
                supported(combined["support"])
                and combined["utility"] is not None
                and combined["utility"] > best
                and admissible(combined, objective)
            ):
                gates.append(
                    {
                        "template": "input_route",
                        "predicate": {
                            "operator": operator,
                            "clauses": [first["predicate"], second["predicate"]],
                        },
                        "routes": routes,
                        "training": combined,
                        "cross_fitted": None,
                        "feature": None,
                    }
                )
    for gate in gates:
        gate.pop("routes", None)
        gate["cheap"] = pairing["rationale"]["cheap"]
        gate["strong"] = pairing["rationale"]["strong"]
    result["gates"] = gates[:8]
    return result
