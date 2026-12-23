"""Production-valid local comparison input shared by installed CLI journeys."""

from provider_cases import model, policy

from seldon_compiler.compile_contract import CompileRequest, LocalConfiguration
from seldon_compiler.local_models import SecretReference


def local_case(function_spec, endpoint, *, credential_env=None):
    spec = function_spec.model_copy(
        update={
            "calls": [call.model_copy(update={"max_tokens": 64}) for call in function_spec.calls]
        }
    )
    requested = CompileRequest.model_validate(
        {
            "spec": spec.model_dump(mode="json"),
            "preferences": {"objective": "quality", "gepa": False},
            "limits": {
                "max_calls": 2000,
                "max_output_tokens": 1000000,
                "max_seconds": 300,
                "max_concurrency": 4,
            },
            "roles": {"candidates": ["custom"]},
            "dataset": {
                "inputs": [
                    {
                        "input": {"text": f"{'bill' if i % 2 else 'support'} item {i}"},
                        "group": f"independent-{i}",
                        "family": "normal",
                    }
                    for i in range(280)
                ]
            },
        }
    )
    credential = SecretReference(env=credential_env) if credential_env else None
    configured = LocalConfiguration(
        models=tuple(
            model(endpoint, credential=credential).model_copy(update={"id": key})
            for key in ("reference", "custom")
        ),
        network=policy(endpoint, allow_loopback_http=True),
    )
    return requested, configured
