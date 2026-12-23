"""Fixed explanations for CLI error codes; never formatted with run data or input values."""

from __future__ import annotations

GENERIC = "The operation did not complete."

_MESSAGES = {
    "arguments_invalid": "A command-line argument is missing or invalid. Run with --help.",
    "input_invalid": (
        "The request or examples file is not valid. Check the JSON syntax and the "
        "request fields against docs/cli.md."
    ),
    "configuration_invalid": (
        "The model configuration is not valid. Check each model's endpoint, protocol, "
        "capabilities and credential reference, and the network policy."
    ),
    "model_not_configured": (
        "A model named in the request's calls or roles is not defined in the model "
        "configuration. Model IDs must match exactly."
    ),
    "role_requires_chat_model": (
        "The original calls and the generation, construction, reflection, judge and "
        "evaluator roles need a model with the 'chat' capability."
    ),
    "generation_model_required": (
        "No examples were supplied, so the compiler must generate inputs. Set "
        "roles.generation, or pass --examples."
    ),
    "evaluation_model_required": (
        "The request asks the compiler to work out how to score outputs. Set roles.evaluator."
    ),
    "judge_model_required": (
        "Rubric or criteria-based scoring needs a judge model. Set roles.judge."
    ),
    "request_output_limit_required": "Every original call needs a max_tokens value.",
    "price_required": (
        "A cost objective, cost constraint or max_cost_usd limit needs prices for every "
        "model the run uses. Add prices to the model configuration or remove the cost setting."
    ),
    "credential_in_data": (
        "A configured credential value appears in the request, examples or a model "
        "response. Remove it from the data. If the key is very short, check that its "
        "environment variable holds the real key."
    ),
    "credential_unavailable": (
        "A model's credential could not be read. Check that the referenced environment "
        "variable or file exists and holds the key."
    ),
    "endpoint_not_allowed": (
        "A model endpoint is outside the allowed network policy. Add its origin to "
        "network.allowed_origins. Local HTTP servers also need allow_loopback_http."
    ),
    "tls_configuration_invalid": "The configured CA file could not be loaded.",
    "provider_connection_failed": "The model endpoint could not be reached.",
    "provider_timeout": "The model endpoint did not respond within network.timeout_seconds.",
    "provider_tls_failed": "TLS verification with the model endpoint failed.",
    "provider_http_failed": (
        "The model endpoint returned an HTTP error. detail.upstream_status has the code "
        "when available. 401 and 403 usually mean a wrong key or model name."
    ),
    "provider_response_invalid": (
        "The model endpoint returned a response that is not OpenAI-compatible chat JSON."
    ),
    "provider_response_too_large": "A model response exceeded network.response_max_bytes.",
    "provider_redirect_refused": "The model endpoint redirected; redirects are refused.",
    "provided_input_invalid": (
        "A supplied example fails the input schema or input checks. detail gives the row "
        "index and the failing check."
    ),
    "examples_conflict": "The request already contains dataset inputs that differ from --examples.",
    "insufficient_evidence": (
        "There are not enough examples to fill the training, development and held-out "
        "sets. Supplied examples must exactly fill them (see 'How many examples' in "
        "docs/cli.md). Generated runs can also stop here when generation yields too few "
        "usable inputs within the limits."
    ),
    "unexpected_extra_groups": (
        "More example groups were supplied than the run uses. Supply exactly the number "
        "described in docs/cli.md, or adjust dataset.training_target."
    ),
    "duplicate_scenario_groups": "The same input appears in more than one group.",
    "run_directory_must_be_new": (
        "compile creates --run-dir, so the path must not exist. Use resume to continue a run."
    ),
    "run_identity_mismatch": (
        "The request or model configuration differs from the one this run was started "
        "with. Start a new run to change them."
    ),
    "private_run_directory_required": (
        "The run directory must be owned by you and not readable by other users (mode 0700)."
    ),
    "run_locked": "Another process is using this run directory.",
    "result_invalid": "The saved run result could not be read.",
    "call_limit": "The run reached limits.max_calls. Partial results are saved.",
    "output_token_limit": "The run reached limits.max_output_tokens. Partial results are saved.",
    "cost_limit": "The run reached limits.max_cost_usd. Partial results are saved.",
    "time_limit": "The run reached limits.max_seconds. Partial results are saved.",
    "unresolved_attempt": (
        "A request was sent but no usable response was recorded, so its cost is unknown. "
        "It is never resent, so this run can't continue; start a new run."
    ),
    "candidate_not_eligible": (
        "That candidate is not eligible for export. Run inspect to list eligible candidates."
    ),
    "artifact_output_must_be_new": "export needs a new --output directory.",
    "artifact_examples_require_opt_in": (
        "The input schema requires an example input in the artifact. Re-run export with "
        "--include-examples if you accept that."
    ),
    "cancelled": (
        "The run was cancelled. Calls that were in flight have unknown outcomes, so start "
        "a new run rather than resuming."
    ),
    "execution_failed": (
        "An unexpected error stopped the run. Include the correlation_id when you report it."
    ),
}

# ValueError codes raised below the CLI boundary that identify an operator-correctable
# request or dataset problem. Anything else stays an opaque execution failure.
INPUT_VALUE_CODES = frozenset(
    {
        "model_not_configured",
        "role_requires_chat_model",
        "generation_model_required",
        "evaluation_model_required",
        "judge_model_required",
        "request_output_limit_required",
        "price_required",
        "duplicate_scenario_groups",
        "unexpected_extra_groups",
    }
)
# Evidence shortfalls are reported with the "incomplete evidence" exit status.
EVIDENCE_VALUE_CODES = frozenset({"insufficient_evidence"})


def message_for(code: str) -> str:
    return _MESSAGES.get(code, GENERIC)
