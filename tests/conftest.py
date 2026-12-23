"""Small public fixtures with hand-checkable measurements and request bindings."""

import pytest
from wheel_probe import make_function_spec

from seldon_compiler.search import Measurement


@pytest.fixture
def measurement():
    def make(key, *, quality=0.99, cost=0.1, latency=100, **fields):
        return Measurement(key, quality, cost, latency, 80, 80, **fields)

    return make


@pytest.fixture
def function_spec():
    return make_function_spec()


@pytest.fixture
def observations():
    def make(pairs):
        return [
            {
                "label": label,
                "prediction": prediction,
                "weight": 1,
                "group": f"group-{index}",
                "role": "development",
            }
            for index, (label, prediction) in enumerate(pairs)
        ]

    return make
