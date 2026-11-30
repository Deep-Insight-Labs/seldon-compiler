"""Freeze scenario groups before optimization; never reassign leaked evidence."""

import random
from collections import defaultdict

from .generation import input_identity


def partition(examples, sizes, seed, *, exact=False):
    groups = defaultdict(list)
    hashes = {}
    for item in examples:
        group = item.get("group")
        if not isinstance(group, str) or not group or not isinstance(item.get("input"), dict):
            raise ValueError("insufficient_evidence")
        # Legacy runs use normalized equality so whitespace/case variants cannot leak.
        key = input_identity(item["input"], exact=exact)
        if key in hashes and hashes[key] != group:
            raise ValueError("duplicate_scenario_groups")
        hashes[key] = group
        groups[group].append(item)
    ordered = list(groups)
    random.Random(seed).shuffle(ordered)
    partitions = []
    cursor = 0
    for size in sizes:
        part = []
        while len(part) < size and cursor < len(ordered):
            part.extend(groups[ordered[cursor]])
            cursor += 1
        if len(part) < size:
            raise ValueError("insufficient_evidence")
        partitions.append(part)
    if cursor != len(ordered):
        raise ValueError("unexpected_extra_groups")
    return partitions


def nested(rows, counts=(32, 80, 160)):
    # Round-robin families so every early screen sees diverse failure modes.
    families = defaultdict(list)
    for row in rows:
        families[row.get("family", "unspecified")].append(row)
    ordered = []
    while any(families.values()):
        for family in sorted(families):
            if families[family]:
                ordered.append(families[family].pop(0))
    return [ordered[: min(n, len(rows))] for n in counts]
