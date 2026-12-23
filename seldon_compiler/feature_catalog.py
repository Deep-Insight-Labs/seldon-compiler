"""Typed routing-feature catalog for conditional-generation-v2 (section 4.1).

Only schema-addressable finite numbers, Booleans and bounded categoricals can
become automatic gates. Identifiers, opaque payloads, timestamps and values that
would select individual rows are rejected with a stable reason so users can
repair their input contract. Rules are structural and statistical; no field
names are special-cased.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

CATALOG_VERSION = "feature-catalog-v1"
MAX_DEPTH = 3
MAX_FIELDS = 64
MAX_CATEGORIES = 16
MAX_CATEGORY_LENGTH = 64
NEAR_UNIQUE_RATIO = 0.5
IDENTIFIER_FORMATS = frozenset(
    {"uuid", "uri", "uri-reference", "email", "hostname", "ipv4", "ipv6"}
)
TIMESTAMP_FORMATS = frozenset({"date-time", "date", "time", "duration"})
_UUID = re.compile(
    r"^[0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{12}$"
)
_HEX = re.compile(r"^[0-9a-fA-F]{16,}$")
_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?)?")
_TOKEN = re.compile(r"^[A-Za-z_-]*\d[A-Za-z0-9_:.-]{5,}$")

# Stable rejection reasons (G01, G06, G08).
OPAQUE_TEXT = "opaque_text"
IDENTIFIER = "identifier"
TIMESTAMP = "timestamp_like"
NEAR_UNIQUE = "near_unique"
HIGH_CARDINALITY = "high_cardinality"
TYPE_INCONSISTENT = "type_inconsistent"
SCHEMA_INCONSISTENT = "schema_inconsistent"
INCOMPLETE = "incomplete_coverage"
CONSTANT = "constant_value"
EXCLUDED = "excluded_by_configuration"


@dataclass(frozen=True)
class Feature:
    pointer: str
    kind: str  # number | boolean | category | rejected
    provenance: str  # declared | observed
    coverage: float
    distinct: int
    weight: float
    groups: int
    operators: tuple[str, ...] = ()
    reason: str | None = None
    values: tuple = field(default=(), compare=False)

    def as_dict(self):
        value = asdict(self)
        value.pop("values")
        value["operators"] = list(self.operators)
        return value


def _escape(key):
    return key.replace("~", "~0").replace("/", "~1")


def _schema_at(schema, pointer):
    for token in pointer[1:].split("/") if pointer else []:
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(schema, dict):
            return None
        schema = (schema.get("properties") or {}).get(token)
    return schema if isinstance(schema, dict) else None


def _leaves(value, pointer="", depth=0, out=None):
    out = {} if out is None else out
    if isinstance(value, dict) and depth < MAX_DEPTH:
        for key in sorted(value):
            _leaves(value[key], pointer + "/" + _escape(key), depth + 1, out)
    else:
        out[pointer] = value
    return out


def _json_type(value):
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number" if (not isinstance(value, float) or math.isfinite(value)) else "invalid"
    if isinstance(value, str):
        return "string"
    if value is None:
        return "null"
    return "structured"


def _declared_type(schema):
    if not schema:
        return None
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind] if kind else []
    if "null" in kinds:
        return "nullable"
    if "enum" in schema and kinds in ([], ["string"]):
        return "string"
    if len(kinds) != 1:
        return None
    return {"integer": "number", "number": "number", "boolean": "boolean", "string": "string"}.get(
        kinds[0], "structured"
    )


def _string_reason(values):
    for value in values:
        stripped = value.strip()
        if len(value) > MAX_CATEGORY_LENGTH or "\n" in value or stripped[:1] in {"{", "["}:
            return OPAQUE_TEXT
    if all(_UUID.match(v) or _HEX.match(v) for v in values):
        return IDENTIFIER
    if all(_TIMESTAMP.match(v) for v in values):
        return TIMESTAMP
    if (
        len(values) >= 4
        and all(_TOKEN.match(v) for v in values)
        and len(set(values)) == len(values)
    ):
        return IDENTIFIER
    return None


def build_catalog(rows, input_schema=None, *, excluded=()):
    """Catalog training inputs. ``rows`` carry ``input``, ``weight`` and ``group``."""
    observed = {}
    for index, row in enumerate(rows):
        for pointer, value in _leaves(row["input"]).items():
            observed.setdefault(pointer, {})[index] = value
    features = []
    total_weight = sum(float(row.get("weight", 1)) for row in rows) or 1.0
    for pointer in sorted(observed)[:MAX_FIELDS]:
        present = observed[pointer]
        values = [present.get(i) for i in range(len(rows))]
        schema = _schema_at(input_schema, pointer) if input_schema else None
        declared = _declared_type(schema)
        provenance = "declared" if declared else "observed"
        types = {_json_type(v) for v in present.values()}
        coverage = len(present) / len(rows) if rows else 0.0
        groups = len({row.get("group") for row in rows})
        distinct = len({repr(v) for v in present.values()})

        def make(
            kind,
            operators=(),
            reason=None,
            *,
            keep=(),
            pointer=pointer,
            provenance=provenance,
            coverage=coverage,
            distinct=distinct,
            groups=groups,
        ):
            return Feature(
                pointer=pointer,
                kind=kind,
                provenance=provenance,
                coverage=coverage,
                distinct=distinct,
                weight=total_weight,
                groups=groups,
                operators=tuple(operators),
                reason=reason,
                values=tuple(keep),
            )

        reason = None
        if pointer in set(excluded):
            reason = EXCLUDED
        elif coverage < 1 or "null" in types or declared == "nullable":
            # Missing or null runtime values fail execution, so they cannot route.
            reason = INCOMPLETE
        elif types & {"structured", "invalid"}:
            reason = OPAQUE_TEXT if "structured" in types else TYPE_INCONSISTENT
        elif declared is not None and types != {declared}:
            reason = SCHEMA_INCONSISTENT
        elif declared is None and len(types) > 1:
            reason = TYPE_INCONSISTENT
        elif schema and schema.get("format") in IDENTIFIER_FORMATS:
            reason = IDENTIFIER
        elif schema and schema.get("format") in TIMESTAMP_FORMATS:
            reason = TIMESTAMP
        elif distinct <= 1:
            reason = CONSTANT
        if reason:
            features.append(make("rejected", reason=reason))
            continue
        kind = next(iter(types))
        if kind == "number":
            integral = all(float(v).is_integer() for v in values)
            operators = ["lt", "le", "gt", "ge"]
            if (
                integral
                and distinct <= MAX_CATEGORIES
                and distinct / len(rows) <= NEAR_UNIQUE_RATIO
            ):
                operators += ["eq", "in"]
            features.append(make("number", operators, keep=values))
        elif kind == "boolean":
            features.append(make("boolean", ["eq"], keep=values))
        else:
            reason = _string_reason(values)
            if reason is None and len(rows) >= 4 and distinct / len(rows) > NEAR_UNIQUE_RATIO:
                reason = NEAR_UNIQUE
            if reason is None and distinct > MAX_CATEGORIES:
                reason = HIGH_CARDINALITY
            if reason:
                features.append(make("rejected", reason=reason))
            else:
                features.append(make("category", ["eq", "in"], keep=values))
    if not features or all(f.kind == "rejected" for f in features):
        finding = "no_typed_routing_features"
    else:
        finding = None
    return {"version": CATALOG_VERSION, "features": features, "finding": finding}


def catalog_evidence(catalog):
    """Diagnostic view: every feature with its eligibility and stable reason."""
    return {
        "version": catalog["version"],
        "finding": catalog["finding"],
        "features": [feature.as_dict() for feature in catalog["features"]],
    }


def _atoms(predicate):
    if predicate.operator in {"all", "any"}:
        return [atom for child in predicate.clauses for atom in _atoms(child)]
    return [predicate]


def predicate_rejection(predicate, catalog, *, output_schemas=None):
    """Q07: why a predicate is ineligible for automatic generation, else ``None``.

    Input atoms must reference an eligible catalog feature with an operator that
    feature allows; ``eq``/``in`` values must be observed categories. Output atoms
    must address a declared enum or Boolean field of the referenced step.
    """
    from .contracts import reference

    by_pointer = {f.pointer: f for f in catalog["features"]}
    for atom in _atoms(predicate):
        root, pointer = reference(atom.source)
        if root != "input":
            schema = _schema_at((output_schemas or {}).get(root) or {}, pointer)
            if not schema or not (schema.get("enum") or schema.get("type") == "boolean"):
                return "uncalibrated_output_field"
            continue
        feature = by_pointer.get(pointer)
        if feature is None:
            return OPAQUE_TEXT
        if feature.kind == "rejected":
            return feature.reason
        if atom.operator not in feature.operators:
            return NEAR_UNIQUE if atom.operator in {"eq", "in"} else "operator_not_allowed"
        if atom.operator in {"eq", "in"}:
            values = atom.value if atom.operator == "in" else [atom.value]
            observed = {repr(v) for v in feature.values}
            if any(repr(v) not in observed for v in values):
                return NEAR_UNIQUE
    return None
