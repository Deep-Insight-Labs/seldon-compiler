# CLI and file reference

Install the package with its `search` extra. The `seldon-compiler` command and
`python -m seldon_compiler.cli` are the same program.

```sh
seldon-compiler validate --request request.json --config models.json [--examples examples.jsonl]
seldon-compiler compile  --request request.json --config models.json [--examples examples.jsonl] --run-dir ./run
seldon-compiler resume   --config models.json --run-dir ./run [--request request.json] [--examples examples.jsonl]
seldon-compiler inspect  --config models.json --run-dir ./run
seldon-compiler export   --config models.json --run-dir ./run --candidate <id> --output ./artifact [--include-examples]
```

| Command | What it does |
| --- | --- |
| `validate` | Checks the request, model roles, prices, input checks and supplied example counts. Makes no model calls and writes nothing. Credentials and network policy are checked when `compile` starts. |
| `compile` | Starts a run. It creates `--run-dir`, so the path must not exist. |
| `resume` | Continues a run whose process stopped between calls, for example after a crash or reboot. A finished or limit-stopped run returns its saved result unchanged. The request and model identities must match the run's. Completed calls are replayed from the run directory, not resent. A run with an uncertain call (see [The run directory](#the-run-directory)) can't be resumed. |
| `inspect` | Prints the summary of the last saved result without changing anything. |
| `export` | Writes the chosen eligible candidate to a new `--output` directory. |

Every command needs `--config`, because model files are not saved with a run. A
run's identity covers the request, model metadata and network policy, but not key
values or key references. Rotating a key therefore doesn't change the run, and
doesn't allow different models or a larger budget either.

## Output, exit codes and errors

Standard output carries one JSON object: the result summary or an error. Progress
events go to standard error as JSON lines; standard error can also carry plain-text
warnings.

| Exit | Meaning |
| --- | --- |
| 0 | Success, including a finished comparison that found no qualifying alternative |
| 2 | Invalid input, configuration or candidate selection |
| 3 | Execution or provider failure |
| 4 | A limit was reached, evidence is incomplete, or a sent request has an unknown outcome |
| 130 | Cancelled |

Errors look like this:

```json
{"status": "failed", "error": "model_not_configured", "message": "A model named in the request's calls or roles is not defined in the model configuration. Model IDs must match exactly.", "correlation_id": "..."}
```

`error` is a stable code. `message` is a fixed explanation of that code; it never
contains your data. Some errors add a `detail` object: the HTTP status of a failed
provider response, or the row and check that rejected an input. Unexpected
failures return `execution_failed`; include its `correlation_id` when you report one.

Codes you are likely to see first:

| Code | Usual cause |
| --- | --- |
| `input_invalid` | The request or examples file isn't valid JSON, or a field fails validation. |
| `configuration_invalid` | A model entry or the network policy is malformed. |
| `model_not_configured` | A model ID in `spec.calls` or `roles` is missing from the model file. |
| `price_required` | A cost objective, cost preference or `max_cost_usd` is set, but a model has no `prices`. The default objective is cost, so either add prices or set `"objective": "quality"` or `"latency"`. |
| `credential_unavailable` | The environment variable or file named by a model's `credential` is missing or empty. |
| `credential_in_data` | A configured key value appears in the request or examples. This also fires when a placeholder key is so short that it matches ordinary text. A model response containing its own key fails with `provider_response_rejected`. |
| `endpoint_not_allowed` | The endpoint's origin isn't in `network.allowed_origins`; it resolves to an address the policy doesn't allow (private ranges outside `allowed_networks`, cloud metadata, link-local); or it is a local HTTP server without `allow_loopback_http`. |
| `provider_http_failed` | The provider returned an HTTP error. `detail.upstream_status` gives the code; 401 and 403 usually mean a wrong key or model name. |
| `insufficient_evidence` | Too few examples to fill the data sets. See [How many examples](#how-many-examples). |
| `unexpected_extra_groups` | More examples than the run uses. See [How many examples](#how-many-examples). |
| `provided_input_invalid` | A supplied example fails the input schema or an input check. See [Input checks](#input-checks). |
| `unresolved_attempt` | A request was sent but no usable answer was recorded: it was cancelled, timed out or, under the default `received_error_policy`, got an HTTP error. Its cost is unknown and it is never resent, so the run can't continue. Fix the cause and start a new run. |

## The request file

The request describes your existing call and how the compiler may explore
alternatives to it. [`examples/request.json`](../examples/request.json) is a
complete example.

```json
{
  "version": "compiler-request-v1",
  "spec": { "...": "your existing call, below" },
  "roles": {"candidates": ["candidate"], "generation": "reference", "construction": "reference"},
  "preferences": {"objective": "quality"},
  "limits": {"max_calls": 2000, "max_output_tokens": 1000000, "max_seconds": 1800, "max_concurrency": 4},
  "dataset": {"training_target": 160},
  "seed": 7
}
```

### `spec`: your existing call

| Field | Meaning |
| --- | --- |
| `calls` | One to three chat requests your application makes, in order. Each has an `id`, a `model` (an ID from the model file) and `messages`, plus optional `max_tokens` (default 2048), `temperature` (default 0), `response_format` or tools. |
| `inputs` | One example input object. It shows the input shape and seeds generated data. |
| `bindings` | How inputs fill the prompt. Each binding replaces the literal `placeholder` text in message `message` (zero-based) of call `call` with the value at `source`, for example `input#/text`. The placeholder must appear exactly once in that message. Strings are inserted as-is; other values as JSON. |
| `output_schema` | JSON Schema of the final output. It must describe an object or array. |
| `input_schema` | Optional JSON Schema that every input must satisfy. |
| `input_checks` | Optional consistency rules on inputs; see [Input checks](#input-checks). |
| `evaluator` | How outputs are compared when you have no labeled examples: `exact` (default), `records` (lists compared as unordered sets of records), `decimal` (numeric strings equal numbers) or `rubric` (judge-graded). |
| `rubric` | Criteria for the `rubric` evaluator, graded by `roles.judge`. |
| `evaluation` | Optional labeled examples, checks, criteria and a task metric. See [How compilation works](how-it-works.md#2-decide-what-counts-as-correct). |
| `reference_program` | Optional. Use it when your application also runs deterministic code or conditional logic around its LLM calls. It describes the whole original workflow as a plan, so alternatives are compared with what your application actually returns. |

With several calls, later calls can use earlier results: a binding `source` of
`classify#/category` refers to the output of call `classify`.

### `roles`: which models do what

Every model named here must exist in the model file.

| Role | Purpose | Needed when |
| --- | --- | --- |
| `candidates` | Models that alternatives may use. Only these are tried. | Always |
| `generation` | Writes synthetic inputs and checks them for duplicates. | You don't supply `--examples` |
| `construction` | Proposes new multi-step programs. | Optional |
| `reflection` | Proposes prompt and program changes from training failures, and edits prompts for GEPA refinement. | Optional; required for routing and refinement |
| `judge` | Grades outputs against a rubric or criteria. | `rubric` evaluator or `evaluation.criteria`; also set it with labeled examples |
| `evaluator` | Works out a scoring method when you ask the compiler to infer one. | Inferred evaluation, or the `rubric` evaluator without a `rubric` |

The models in `spec.calls` run the original call. All roles except `candidates` need
chat models.

### `preferences`: what "better" means

| Field | Default | Meaning |
| --- | --- | --- |
| `objective` | `cost` | With a quality floor (`quality`, or a minimum on the task metric), rank alternatives that meet it by `cost`, `latency` or `quality`. Without a floor, ranking is quality-first. `cost` needs prices for every model. |
| `quality` | none | Minimum quality (0–1) an alternative must reach. |
| `max_cost_ratio` | none | Maximum cost relative to the original (0–1). |
| `max_latency_ratio` | none | Maximum p95 latency relative to the original. |
| `max_p95_ms` | none | Absolute p95 latency ceiling in milliseconds. |
| `max_cost_per_1000` | none | Maximum USD per 1,000 calls. |
| `acceptance` | `point` | `point` compares estimates. `confidence` requires the lower confidence bound to meet the quality floor. |
| `metric_constraints` | none | Bounds on task metrics, such as minimum recall. They must hold at the 95% confidence bound. |
| `gepa` | `false` | Enable GEPA prompt refinement. Needs the `search` extra and a `reflection` model. |

Preferences order the results and appear in the report as met or missed. They do not
hide alternatives that miss them.

### `limits`: hard caps on the run

| Field | Meaning |
| --- | --- |
| `max_calls` | Total model calls across all roles. |
| `max_output_tokens` | Total output tokens across all calls. |
| `max_seconds` | Wall-clock deadline from the start of the run. Time keeps counting while a run is stopped. |
| `max_concurrency` | Maximum calls in flight at once. |
| `max_cost_usd` | Optional spend cap. Needs prices for every model. |

Before sending each call, the compiler reserves its worst-case output tokens and cost.
It then settles the actual usage the provider reports, or keeps the worst case if no
usage is reported. Before search starts, up to half of the remaining budget is set
aside for the final held-out comparison and timing, so search cannot use it. If even
that isn't enough, the run ends partial. Resume cannot raise limits.

### `dataset` and `seed`

`dataset.training_target` (32–640, default 160) sets the training set size for
unlabeled runs. `dataset.inputs` holds supplied inputs; `--examples` fills it from a
file. `seed` fixes the random choices: shuffles, splits and exploration.

## Examples file

`--examples` takes JSON Lines, one input per line:

```json
{"input": {"text": "How do I update my invoice address?"}, "group": "ticket-1042"}
{"input": {"text": "The app crashes when I upload a PDF"}, "group": "ticket-1043", "family": "attachments"}
```

- `input` must match the call's inputs and any `input_schema`.
- `group` is required. Rows in the same group always land in the same data set, so
  put near-copies of one case in one group to stop them leaking from training into
  the held-out set.
- `family` is optional. Screening rounds interleave families, so early rounds see
  varied cases.
- Identical inputs and overlaps with evaluation examples are rejected.

The file can be up to 8 MiB and 10,000 rows, with no blank lines. Its rows become
part of the request before the run identity is computed, so `resume` accepts only
the identical file.

### How many examples

Supplied examples must fill the data sets exactly, because every group is assigned
to one set:

| Request | Training | Development | Held-out | Total |
| --- | --- | --- | --- | --- |
| No labeled examples, default `training_target` | 160 | 40 | 80 | **280** |
| No labeled examples, `training_target` = T | T | 40 | 80 | T + 120 |
| Labeled examples with a task metric | from your labeled examples | from your labeled examples | your held-out labeled examples, plus unlabeled inputs | 80 unlabeled inputs (16 if too few labeled examples to hold any out) |

These totals count rows. Each set takes whole groups until it reaches its row count,
so with one row per group you need exactly the total: 279 rows fail with
`insufficient_evidence` and 281 with `unexpected_extra_groups`, both reported by
`validate`. Larger groups can overshoot a set and leave too few rows for the next. Without
`--examples`, the generation model writes the inputs.

## Model file

```json
{
  "version": "compiler-models-v1",
  "network": {"allowed_origins": ["https://api.openai.com"]},
  "models": [
    {
      "id": "candidate",
      "upstream_model": "gpt-5.4-nano",
      "endpoint": "https://api.openai.com/v1/chat/completions",
      "protocol": "openai-chat-completions",
      "capabilities": ["chat", "structured_output"],
      "param_aliases": {"max_tokens": "max_completion_tokens"},
      "context_length": 128000,
      "max_output_tokens": 16384,
      "credential": {"env": "OPENAI_API_KEY"},
      "prices": {"input_per_million": "0.20", "output_per_million": "1.25",
                 "source": "provider price page", "observed_at": "2026-12-01T00:00:00Z"}
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `id` | The name used in the request. |
| `upstream_model` | The model name sent to the provider. |
| `endpoint` | The full POST URL, not a base URL. |
| `protocol` | `openai-chat-completions`, or a native protocol (below). |
| `capabilities` | What the deployment supports: `chat`, `structured_output`, `tools`. Unsupported capabilities fail before the call. |
| `context_length`, `max_output_tokens` | Limits you declare for this deployment. Inputs that don't fit are refused before sending. |
| `credential` | `{"env": "NAME"}` or `{"file": "/path"}`. Omit it for unauthenticated local servers. |
| `auth_header` | `Authorization` (Bearer, default), `X-API-Key` or `api-key`. |
| `param_aliases` | `{"max_tokens": "max_completion_tokens"}` for endpoints that require the newer name, such as OpenAI's GPT-5 family. It changes only the outgoing field name. |
| `prices` | USD per million input and output tokens, with a `source` and an `observed_at` time. Needed for cost objectives and `max_cost_usd`. |
| `revision` | Optional identity of the deployment. Required for native models. |

`network` controls where the compiler may connect:

| Field | Meaning |
| --- | --- |
| `allowed_origins` | Required. Every endpoint's scheme, host and port must be listed. |
| `allow_loopback_http` | Allow plain HTTP to `127.0.0.1` and other loopback addresses, for local servers. Plain HTTP is never allowed elsewhere. |
| `allowed_networks` | Private CIDR ranges that HTTPS endpoints may resolve to, for self-hosted endpoints on your network. |
| `ca_file` | A private certificate authority for TLS. |
| `timeout_seconds` | Per-request timeout (default 60, at most 300). |
| `response_max_bytes` | Largest accepted response (default 2 MiB). |
| `received_error_policy` | `stop` (default) stops the run on an HTTP error and leaves that call uncertain, so the run can't be resumed. `fail_row` records the row as failed and continues. |
| `usage_overrun_policy` | `stop` (default) stops when reported usage exceeds the reserved bound. `record` records it and continues. |
| `connect_retries` | Retries (0–3) for connections that never sent a request. |

Changing the model file's models or network policy starts a different run. Create a
new run directory instead of resuming.

### Native extraction and classification models

Besides chat models, candidates can use two families of specialised small models
that return structured answers directly.

- **GLiNER2** extraction models from [Fastino](https://fastino.ai) find labelled spans
  or records in text, or classify text into fixed labels. Use
  `protocol: "fastino_gliner"` and `capabilities: ["extract"]`.
- **System One** decision models from [TypeSafe](https://typesafe.ai), such as Jev,
  answer fixed multiple-choice, yes/no, probability or scale questions. Use
  `protocol: "system_one"` and `capabilities: ["choice"]`.

Native models can only be candidates; every other role needs a chat model. The
compiler pairs them with LLM steps where needed, for example extracting spans with
GLiNER2 and then writing a summary with an LLM.

```json
{
  "id": "pii-extractor",
  "upstream_model": "fastino/gliner2.5-multi-v1",
  "endpoint": "https://api.fastino.ai/v1/chat/completions",
  "protocol": "fastino_gliner",
  "capabilities": ["extract"],
  "native_modes": ["legacy", "spans", "records"],
  "revision": "operator-verified-deployment-revision",
  "context_length": 4096,
  "max_output_tokens": 4096,
  "auth_header": "X-API-Key",
  "credential": {"env": "FASTINO_API_KEY"}
}
```

- `native_modes` lists what the deployment supports. For GLiNER2 these are
  classification (`legacy`), `spans` and `records`. For System One they are
  per-field questions (`legacy`) and pairwise match decisions (`pairs`).
- System One models also declare `native_answers`, chosen from `choice`, `boolean`,
  `noul` (a probability) and `score` (a scale), and `native_max_levels` for scales.
- `native_profile.host` describes a host's wire format for System One: `state_form`
  (`messages`, `json` or `text`), `legend_format` (`object` or `array`) and `envelope`
  (`none` or `workers_ai`).
- `revision` is an identity you assign to the deployment. It doesn't prove that the
  provider's weights are unchanged.

Declaring a model doesn't establish that it suits your task; the comparison does.

## Optional behaviors

As the README explains, each request records the version of every compiler behavior
it uses. Omit `semantics` from the request to get the current defaults; this is the
right choice for most runs.

To opt in to a non-default behavior, add a `semantics` block. Three defaults apply
only when the block is absent: fields you omit from a written block fall back to older
behavior (the original generation plan, the strict proof count and no input checks
before spending). So start from these three lines and add what you need:

```json
"semantics": {
  "generation_plan_version": "generation-plan-v3",
  "task_proof_policy": "best-effort-v1",
  "input_admission_policy": "input-admission-v1"
}
```

The behaviors you can choose:

| Behavior | Default | How to choose it | What changes |
| --- | --- | --- | --- |
| **Small generated dataset** | off | `"generation_version": "dataset-v7"` and `"generation_plan_version": "generation-plan-v4"` (set both) | Generates a smaller set: 60 training, 20 development and 40 held-out inputs, or half that for long, nested or multi-call inputs. Each row names its situation in one line, so later batches can avoid repeats. Only malformed rows and exact duplicates are removed; there is no model-based duplicate check. Generation stops at the target, after two rounds add nothing new, or at twice the target in attempts. If fewer inputs arrive, the sets shrink proportionally. Faster and cheaper; a paraphrase can occasionally land on both sides of a split. |
| **Best-effort labeled proofs** | on | `"task_proof_policy": "best-effort-v1"`; remove it for the strict count | With labeled examples, the compiler also generates up to 80 unlabeled inputs to check that alternatives run reliably on varied data. Best-effort keeps going with fewer if generation limits are reached, and records the shortfall in the report. The strict policy fails the run instead. |
| **Input checks before spending** | on | `"input_admission_policy": "input-admission-v1"` | Checks every generated, supplied and labeled input against the input schema and `input_checks` before it can cost money. Invalid generated rows are dropped and counted; an invalid supplied row stops the run before any call. Inputs are never rewritten. |
| **Native-model refinements** | off | `"native_kernels": "native-kernels-v1"` | Lets candidates add span propagation after native extraction (re-marking other exact occurrences of accepted values), and option descriptions to native choice questions. Exports need the runtime version that reads these steps. |

`generation_plan_version` selects how generation batches are planned. Leave it at the
default unless you opt in to the small dataset. The default plan sizes batches to fit
the generation model's output limit, gives each row its own identity, and replaces
rows that a provider truncated. `generation_version` also accepts older dataset
versions, kept so historical requests replay unchanged. The remaining `semantics`
fields have a single allowed value. They exist so that a saved request keeps naming
the behavior it was created with.

## Input checks

`spec.input_checks` declares rules your inputs must satisfy, so inconsistent data is
rejected before it is scored or costs money:

```json
{"input_checks": {"version": "input-checks-v1", "checks": [
  {"id": "source_spans", "kind": "spans", "source": "input#/text", "items": "input#/spans"},
  {"id": "candidate_ids", "kind": "unique", "items": "input#/candidates", "key": "/id"}
]}}
```

Available kinds: `spans` (span offsets match the source text), `unique`,
`foreign_key`, `compare`, `length` and `decimal_total`. A check can have a `when`
condition on other input fields. The [runtime README](https://github.com/Deep-Insight-Labs/seldon-runtime#input-checks)
documents each kind. The same checks run again in the runtime before every
execution.

A rejected supplied row produces an error such as:

```json
{"error": "provided_input_invalid", "detail": {"input_source": "dataset", "row_index": 2, "check_id": "source_spans", "reason": "invalid_span_review_coordinates", "paths": ["input#/text", "input#/spans"]}}
```

`row_index` is zero-based. Input values are never echoed.

## The run directory

| File | Contents |
| --- | --- |
| `request.json` | The frozen request, including supplied examples. |
| `manifest.json` | The run identity. |
| `state.sqlite3` | Every call attempt, its usage and receipts, and checkpoints. This is the source of truth for accounting and resume. |
| `result.json` | The authoritative result. |
| `report.json` | The comparison report, a convenience view of the result. See [Reading the report](report.md). |

Directories are created with mode 0700 and files with 0600. Writes replace whole
files atomically. Input files must be regular files no larger than 8 MiB; symlinks,
duplicate JSON keys and non-finite numbers are rejected. Before anything is saved or
exported, it is checked for the configured key values. That check doesn't detect
other secrets or personal data.

One process writes a run at a time.

- **Uncertain calls.** Ctrl-C cancels in-flight calls and records them as uncertain.
  Timeouts, and HTTP errors under the default `received_error_policy`, are also
  recorded as uncertain. An uncertain call may already have been charged, so it is
  never resent, and a run containing one can't be resumed. Start a new run.
- **Received failures.** An answer that is malformed, refused or truncated is recorded
  with its actual usage, and resume replays that failure without resending.
- **Resumable stops.** A run whose process stopped between calls resumes from its
  saved state. A run that finished or reached a limit keeps its saved result; resume
  returns it unchanged and can't raise limits.

## Export

`export` needs an eligible candidate ID from `compile` or `inspect`. It writes:

- `manifest.json`: the plan, your call specification, the behavior versions, the
  capabilities each model needs, the minimum runtime version, and digests. It is
  validated with the installed runtime before it is written.
- `evidence.json` (optional): the candidate ID and a summary of input checks,
  without any input content.

The output directory must not exist. An I/O failure can leave a partial private
directory behind for inspection; retry into a new directory.

By default, export removes evaluation examples and the example input. If your input
schema makes the example input impossible to remove, export fails with
`artifact_examples_require_opt_in`; pass `--include-examples` to accept including
it. Prompts, schemas and enum values stay in the export because the plan needs them,
and they may contain your data. Digests detect changes to the manifest. They don't
prove who produced it, so only run exports from a producer you trust.
