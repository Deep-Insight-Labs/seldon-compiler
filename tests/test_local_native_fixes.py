"""Local native compilation fixes found by the native-kernel expansion experiment.

Each case stopped every local compilation that configured a native candidate.
"""



from seldon_compiler.components import registry
from seldon_compiler.frozen_options import SPECIALIST_FEEDBACK_ADMISSION
from seldon_compiler.local_models import LocalModel
from seldon_compiler.preparation import candidate_primitives


def gliner(endpoint="https://api.fastino.ai", context_length=4096):
    return LocalModel(
        id="gliner",
        upstream_model="fastino/gliner2.5-multi-v1",
        endpoint=f"{endpoint}/v1/chat/completions",
        protocol="fastino_gliner",
        capabilities=("extract",),
        native_modes=("legacy", "spans"),
        context_length=context_length,
        max_output_tokens=4096,
        revision="operator-revision",
    )


def test_local_native_primitives_carry_a_pin_for_proposal_registries():
    """The construction role's registry reads ``qualified_pin``; locals raised KeyError."""
    jev = LocalModel(
        id="jev",
        upstream_model="jev-1.13.0",
        endpoint="https://api.typesafe.ai/v1/systemone",
        protocol="system_one",
        capabilities=("choice",),
        native_modes=("legacy",),
        native_answers=("choice",),
        context_length=32768,
        max_output_tokens=2048,
        revision="operator-revision",
    )
    primitives = candidate_primitives(["jev"], {"jev": jev})
    assert primitives[0]["qualified_pin"] == "operator-revision"
    entries = registry(["nano"], primitives, version=SPECIALIST_FEEDBACK_ADMISSION["registry"])
    assert any(c.get("qualified_pin") == "operator-revision" for c in entries["components"])
