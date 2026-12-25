# Seldon Compiler

Seldon Compiler turns an LLM call your application already makes into a cheaper or
faster program that returns the same type of output. The program can combine
deterministic code for exact steps such as parsing, arithmetic and lookups;
machine-learning models that extract spans or assign labels; fast decision models
that answer yes/no or multiple-choice questions in a single pass; and LLMs, from
small to frontier, for steps that need language understanding. Each candidate is
measured against the original call on your data, and the original call remains the
fallback.

![The same function, two implementations. Top: a single frontier LLM call parses a support ticket, extracts entities, chooses a queue, drafts a reply and formats the JSON in one prompt. Bottom: a compiled program where deterministic code parses the ticket, an ML model extracts names and order IDs, a decision model chooses the queue from fixed labels, a small LLM drafts the reply, and code assembles the output and checks its schema. Both return the same typed output, and the original call runs as a fallback if a check fails.](https://raw.githubusercontent.com/Deep-Insight-Labs/seldon-compiler/main/docs/images/call-vs-program.png)

## An LLM call that does a fixed job is a function

Developers often use one LLM call for a job that used to be an ML or NLP pipeline:
classify a ticket, extract entities, match a record against a catalog. The call is
quick to build, and the prompt hides the pipeline underneath.

We built our own pipelines this way, for LLM trace analysis and for scrubbing PII
from AI training data. A frontier model did every step, including steps that a small
model or a few lines of code handle more cheaply and more reliably. Our PII reviewer
recognized entities well but got character offsets wrong. When the model returned
quotations and code computed the offsets, accuracy went up and cost went down. That
fix was easy to find for one call. Doing the same for every call, and proving each
change was no worse, was not.

## Compiling a regular LLM call

Many LLM calls have the form `LLM(P, x)`. `P` is a fixed task description and `x` is
changing program state: a ticket becomes a queue name, an invoice becomes a vendor
ID. Once `P` is fixed, the application no longer depends on a model. It depends on a
typed function, `f_P(x)`, and on the conditions under which that function's behavior
is acceptable.

We call this **Semantic Compute**: separate what a function means from the machinery
that runs it. The frontier model is the first implementation, a semantic interpreter
that can run almost any `P`. An interpreter is the most general way to run a program
and rarely the cheapest. Once a task repeats, you can specialize it, which is what
compilers do.

A compiled `f_P` can mix whatever fits each part of the task. Plain code handles
parsing, arithmetic and lookups. Decision models make classification choices.
Extraction models such as GLiNER2 find spans. Smaller LLMs handle steps that need
language understanding but not a frontier model. The frontier model stays where
nothing cheaper holds up, and the original call remains the fallback. The caller
still gets the same type back. The result may be a single model swap, which is a
perfectly good outcome.

## What the compiler does

The compiler searches a bounded set of implementations of `f_P`. It runs each one
and the original call on the same inputs, scores them against the original's outputs
or your labeled examples, and confirms the best on held-out data. You get a report of
what held up. If you choose an alternative, you can export it as a data-only plan
that [`seldon-runtime`](https://github.com/Deep-Insight-Labs/seldon-runtime) runs
inside your application.

The evidence covers only the inputs you test. Matching the original's outputs can
reproduce its mistakes, and a matching schema doesn't prove matching behavior.

Everything runs on your machine against model endpoints you configure. You don't
need a Seldon account, a hosted service or a database. The project is unrelated to
SeldonIO.

Alternatives the compiler can try:

- **A different model** for the same prompt, for example a smaller model of the
  same family or a model served on your own hardware.
- **Deterministic steps** that replace a model call when code can produce the
  answer, such as parsing JSON or summing values.
- **Multi-step programs** that split a task into smaller steps, chunk long inputs, or
  pair an extraction or classification model with a general LLM.
- **Prompt refinements** proposed from the training failures of earlier candidates.
- **Routing** that sends easy inputs to a cheap route and the rest to a stronger
  one. A routed program is kept only if it beats both routes on its own.

No improvement is guaranteed. A report that finds no qualifying alternative is a
valid outcome, and nothing is deployed for you.

## Results

Each row compares an original LLM call with the program Seldon selected, on the
same inputs. Not every program was better on every measure; the trade-off column
is part of the result.

| Workload | Program selected | Quality (original → selected) | Cost (original → selected) | Trade-off |
| --- | --- | --- | --- | --- |
| Agent trace extraction, 80 held-out checks | Smaller model (Luna), original call as fallback | 74/80 → **76/80** checks | $0.0080 → **$0.0016** per request | Better and 5× cheaper; p95 4.8 s → 3.8 s |
| PII review, PrivacyBench, 5,198 messages | Same model returns quotes; code computes offsets | 86.00% → **87.44%** overlap F1 | $14.36 → **$9.38** per M input characters | Better and 35% cheaper; specialist detectors still scored higher F1 |
| NeMo Anonymizer validator, 5,198 messages | Model selection: GPT-5.4 nano | 95.44% → **93.91%** overlap F1 | $34.36 → **$18.16** per run | 47% cheaper, −1.5 pts F1; 28.7% more characters left uncovered |
| Payment risk, 4,500 cases | Specialist decision model | 22.81% → **31.82%** F1; precision 65% → 22% | $6.77–6.83 → **$0.055** per 1,000 cases | +9 pts F1, ~124× cheaper; precision fell and a precision target was not met |
| PII detection, 66 documents | Extraction model, then deterministic projection | 100% → **92.4%** entities covered | ≈ $1.14 → **$0.00014** for all documents | ~8,000× cheaper; missed some bare first names |

These runs used [Seldon](https://seldon-ai.com), the hosted service built on this
compiler. The original calls ran on GPT-5.6 Sol, or on GPT-5.6 Luna for PII review
and NeMo. Costs are measured API charges and exclude one-time search costs (for
example $10.85 for PII review). Results are on synthetic or public data and don't
predict results on your inputs. Write-ups:
[trace extraction and PII detection](https://seldon-ai.com/blog/we-fired-the-frontier-model),
[PII review and NeMo](https://seldon-ai.com/blog/lower-cost-pii-review-for-data-vendors),
[payment risk](https://seldon-ai.com/blog/before-you-fine-tune-compile).

## Try it without an API key

The repository includes a demo that starts two fake models on `127.0.0.1`. It
compiles the [sample classification request](examples/request.json), exports the
chosen plan and runs that plan with `seldon-runtime`. Nothing leaves your machine.

```sh
git clone https://github.com/Deep-Insight-Labs/seldon-compiler
cd seldon-compiler
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install 'seldon-compiler[search]'
python examples/offline_demo.py
```

It finishes in under a minute:

```text
Status: completed; eligible alternatives: 1
Quality relative to the original: not_worse
Cost per call relative to the original: 0.06x
p95 latency relative to the original: 1.07x
Exported to .../offline-demo/artifact; runtime outputs: [{"category": "billing"}, {"category": "technical"}]
```

The two fake models give identical answers, and the cheaper one is priced at 6% of
the original. So the demo shows how the workflow fits together, not a real quality
trade-off. The latency ratio varies from run to run. The run directory
`offline-demo/run` contains the full [report](docs/report.md).

## Compile your own call

Requirements: Python 3.12 or later on Linux or macOS. CI tests Python 3.12 on Linux.
Windows is not supported.

```sh
python -m pip install 'seldon-compiler[search]'
```

The `search` extra adds the SMAC scheduler and optional GEPA prompt refinement.
Without it the compiler uses a simpler built-in schedule.

**1. Describe the call.** A request file holds your existing call: its messages,
model, `max_tokens`, how inputs fill the prompt, and the JSON schema of the output.
It also lists the models to try, your objective and hard limits on the run.
[`examples/request.json`](examples/request.json) is a complete single-call example,
and the [CLI guide](docs/cli.md#the-request-file) describes every field. The output
must be structured JSON (an object or array), because that is how answers are
compared.

**2. Configure models.** A model file says where each model lives, what it can do and
how to find its key. Start from [`examples/models.openai.json`](examples/models.openai.json)
for OpenAI or [`examples/models.local.json`](examples/models.local.json) for a local
OpenAI-compatible server such as Ollama or vLLM. Any endpoint that implements OpenAI
chat completions with JSON-schema structured output should work. Keys come from
environment variables or files, never from the command line, and never appear in
run files or exports.

**3. Run it.**

```sh
export OPENAI_API_KEY=...
seldon-compiler validate --request examples/request.json --config examples/models.openai.json
seldon-compiler compile  --request examples/request.json --config examples/models.openai.json --run-dir ./run
seldon-compiler inspect  --config examples/models.openai.json --run-dir ./run
seldon-compiler export   --config examples/models.openai.json --run-dir ./run \
  --candidate <eligible-candidate-id> --output ./artifact
```

`validate` makes no model calls. `compile` prints machine-readable progress on
standard error and a summary on standard output. If its process stops between calls,
`resume` continues the same run without resending completed calls. A call that was in
flight when the run stopped has an unknown outcome; such a run can't be resumed, so
start a new one.

**4. Run the result in your application.** Install only the runtime there
(`pip install seldon-runtime`). The export's `manifest.json` names the models the
plan needs, including the original model, which serves as a fallback. (A small
`evidence.json` beside it records input-check counts and nothing else.) The manifest
contains no endpoints or keys, so you connect each model to your own client:

```python
import asyncio, json, os, urllib.request
from seldon_runtime.artifact import ModelRequirements, RuntimeBinding, load_artifact
from seldon_runtime.tool_wire import decode_output

ENDPOINT = "https://api.openai.com/v1/chat/completions"
DEPLOYMENTS = {"reference": "gpt-5.4", "candidate": "gpt-5.4-nano"}  # your model names


def binding(name):
    def post(payload):
        body = {"model": DEPLOYMENTS[name], **payload}
        # GPT-5 models take max_completion_tokens instead of max_tokens.
        body["max_completion_tokens"] = body.pop("max_tokens")
        body = json.dumps(body).encode()
        request = urllib.request.Request(
            ENDPOINT,
            data=body,
            headers={
                "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return decode_output(json.loads(response.read(1_048_576)), payload)

    async def invoke(payload):
        return await asyncio.to_thread(post, payload)

    # Match max_output_tokens and revision to your model file; context may be larger.
    supported = ModelRequirements(
        protocol="openai-chat-completions",
        capabilities=("chat", "structured_output"),
        context_length=128000,
        max_output_tokens=16384,
        revision=None,
    )
    return RuntimeBinding(supported, invoke)


async def main():
    artifact = load_artifact("./artifact")
    bindings = {name: binding(name) for name in artifact.manifest.models}
    result = await artifact.run({"text": "How do I update my invoice address?"}, bindings=bindings)
    print(result.output, result.fallback_used)


asyncio.run(main())
```

The [runtime README](https://github.com/Deep-Insight-Labs/seldon-runtime#run-a-compiled-plan)
explains how bindings are checked. [`examples/offline_demo.py`](examples/offline_demo.py)
is a complete working version against the fake models.

### What a run costs

You pay your provider for every call the compiler makes. With the 280 supplied
examples in the demo and one candidate model, a run made 860 model calls: 600 to
the original model and 260 to the candidate. If you don't supply examples, the
generation model writes them first. More candidates, prompt refinement and routing
each add calls.

The run's `limits` cap calls, output tokens, wall-clock time and concurrency, and the
compiler stops cleanly when one is reached. Add `max_cost_usd` to also cap spend; this
needs prices for every model, as in the OpenAI example. Part of the budget is held
back for the final held-out comparison, so search cannot use it all. Unknown prices
are reported as unknown, never as zero.

## How it works

![One compile run: inputs are split into training, development and held-out sets; search builds, screens and improves candidates on training and development data; a frozen shortlist is confirmed on the held-out set and the chosen plan is exported to seldon-runtime](https://raw.githubusercontent.com/Deep-Insight-Labs/seldon-compiler/main/docs/images/compile-run-opaque.png)

1. **Build a test set.** Supply inputs with `--examples`, or let a generation model
   write varied realistic inputs from your example. Inputs are checked against your
   input schema and optional declared consistency rules before any money is spent.
   They are then split into training, development and held-out sets. Related inputs
   stay in the same set.
2. **Decide what counts as correct.** By default the original call's output on each
   input is the expected answer, and the compiler first checks that the original
   gives the same answers when it runs twice. If you provide labeled examples and a
   metric such as F1 or exact match, those labels are used instead. Open-ended
   outputs can be graded by a judge model against a rubric.
3. **Search.** Candidates are screened on growing samples of the training set. With
   labeled examples, only the leaders advance to larger samples, so weak ones are
   dropped cheaply. Prompt refinements and routing are proposed from
   training results only.
4. **Confirm.** A shortlist of up to four candidates is chosen from search results
   and frozen. The shortlist and the original then run on the held-out set, which no
   proposal ever saw. A timing pass compares their latency.
5. **Report.** Each shortlisted alternative is labeled **not worse** or **worse**
   than the original, or **unknown** when the evidence can't tell. The report shows
   paired cost and latency ratios on the same inputs.

[How compilation works](docs/how-it-works.md) has pseudocode for a whole run and
covers each stage in detail, and [Reading the report](docs/report.md) explains the
output files.

### Runs are reproducible

A request records the version of every compiler behavior it depends on: how data is
generated, how outputs are scored, how winners are picked. A run keeps those
behaviors even after you upgrade the compiler, so `resume` replays exactly what was
started. Improved behaviors ship as new, opt-in versions and never silently change an
old request. The [request reference](docs/cli.md#optional-behaviors) lists the
behaviors you can choose.

### Safety and privacy

- Run directories contain your prompts, inputs and outputs. They are created
  private to your user (mode 0700, files 0600). Treat them like customer data.
- A request that was sent but never answered is never resent, so an interrupted run
  can't double-charge you.
- Endpoints must be listed in the model file's network policy. Every resolved address
  is checked against it; redirects and cloud metadata addresses are refused, and proxy
  environment variables are ignored.
- Export strips endpoints, key references and, by default, evaluation examples.
  Prompts and schemas remain, because the plan needs them.
- The compiler accounts for one run in one process. It is not an organization-wide
  spending control.

## Documentation

| Guide | Covers |
| --- | --- |
| [CLI and file reference](docs/cli.md) | Commands, request and model files, example counts, exit codes, errors |
| [How compilation works](docs/how-it-works.md) | Each stage, model roles, scoring and selection |
| [Reading the report](docs/report.md) | `report.json` and `result.json` fields |
| [Architecture](docs/architecture.md) | Module map, extension points and invariants for contributors |
| [Releasing](docs/releasing.md) | Maintainer release process and build provenance |

The compiler is also a library; `seldon_compiler.compile.compile` is the async
entry point. The [architecture guide](docs/architecture.md#using-the-library)
shows how to call it with your own provider adapter.

## Related projects

- [`seldon-runtime`](https://github.com/Deep-Insight-Labs/seldon-runtime) runs exported
  plans. The compiler depends on an exact runtime version.
- [Seldon](https://seldon-ai.com) is the hosted service built on this compiler. It adds
  managed serving behind a stable endpoint, activation and rollback, fallback and a
  dashboard. The [`seldon-sdk`](https://github.com/Deep-Insight-Labs/seldon-python)
  CLI connects to it.

## Contributing and support

Bug reports, questions and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).
Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Releases up to and
including `0.1.0.dev13` were published under the Elastic License 2.0 and keep that
license. Third-party notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
