# Reading the report

A finished run leaves two result files in the run directory:

- `result.json` is authoritative. It holds the run status, the candidate plans and
  their evidence.
- `report.json` is the comparison report, a readable view of the same evidence.

`seldon-compiler inspect` prints a short summary of the result.

## Run status (`result.json`)

| `status` | Meaning | Exit |
| --- | --- | --- |
| `completed` | The shortlist was confirmed on held-out data and timed, and at least one alternative is eligible for export. | 0 |
| `no_alternative` | The run finished, but no alternative is eligible. This is a valid answer: keep your current call. | 0 |
| `partial` | A limit was reached, or the evidence was incomplete or unreliable, for example because the original call gave different answers on a re-run. | 4 |
| `cancelled` | You interrupted the run. Evidence gathered so far is kept. | 130 |

`stop_reason` gives the limit or cause when there is one, such as `call_limit`,
`time_limit` or `cancelled`. `warnings` can include `quality_unreliable`.

## The comparison report (`report.json`)

The excerpt below is from the [offline demo](../examples/offline_demo.py), trimmed for
length. It is the actual output for two fake models that give identical answers.

```json
{
  "recommendation": "available",
  "synthetic_only": true,
  "alternatives": [
    {
      "role": "pick",
      "deployment_eligible": true,
      "quality_relative_to_reference": "not_worse",
      "program": {"steps": [{"id": "classify", "op": "llm", "call": "classify", "model": "candidate"}], "fallback": true},
      "report": {
        "provenance": "held_out",
        "measurement_status": "complete",
        "candidate": {"samples": 80, "passed": 80, "quality": 1.0, "cost": 9.6e-06, "p50_ms": 46.4, "p95_ms": 55.7, "fallback_rate": 0.0, "execution_failures": 0},
        "reference": {"samples": 80, "passed": 80, "quality": 1.0, "quality_source": "stability_rerun", "cost": 0.00016, "p50_ms": 47.8, "p95_ms": 134.5},
        "paired": {"samples": 80, "cost_ratio": 0.06, "p50_ratio": 0.97, "p95_ratio": 0.41, "quality_delta": 0.0},
        "comparability": {"cost": "comparable", "latency": "comparable", "quality": "comparable"},
        "findings": [
          "Best observed among evaluated candidates; unavailable or incompletely screened programs are excluded from ranking.",
          "Reference quality is its agreement with an independent re-run of itself.",
          "One paired timing pass measures the selected candidate and original. Tail latency is descriptive."
        ]
      }
    }
  ]
}
```

Read it top-down:

1. **`recommendation`** is `available` when at least one alternative is not labeled
   `worse` (including `unknown`), and `none` otherwise.
2. **Each alternative** has:
   - a `role`: `pick` (the best overall), `best_direct` (the best plain model
     substitution) or `alternative` (cheapest, fastest or next best);
   - its `program` (the plan);
   - `deployment_eligible`, which says whether `export` will accept it;
   - `quality_relative_to_reference`: `not_worse`, `worse` or `unknown`. See
     [How compilation works](how-it-works.md#6-select-and-report).
3. **`report.candidate` and `report.reference`** describe each program:
   - `samples`, `passed` and `quality`: the number of inputs scored, the number that
     passed, and the pass rate or metric;
   - `cost`: mean USD per execution across all attempts, including failures, or null
     when prices are unknown;
   - `p50_ms`, `p95_ms` and `p99_ms`: latency;
   - `execution_failures`, `refusals` and `fallback_rate`: how often the program
     failed, refused or fell back to the original.

   The reference's `quality` in an unlabeled run is its agreement with its own re-run,
   which tells you how stable the answer key is.
4. **`report.paired`** compares the two on the same inputs:
   - `cost_ratio`: 0.06 means 6% of the original's cost;
   - `p50_ratio` and `p95_ratio`: latency ratios;
   - `quality_delta`: the quality difference.

   Paired numbers are the ones to quote.
5. **`report.comparability`** says whether quality, cost and latency were measured on
   comparable inputs. Don't compare figures marked `not_comparable`.
6. **`report.provenance`** is `held_out` when the figures come from the final held-out
   comparison, and `search` when they come only from training or development measurements.
7. **`report.findings`** lists plain-language caveats that apply to this alternative.

## Other report fields

| Field | Meaning |
| --- | --- |
| `measurement_status` | `complete`; `incomplete` (some inputs unresolved or unmeasured, timing incomplete, or figures not from the held-out set); or `unreliable` (the answer key or judge failed its stability checks). |
| `evidence_sources`, `synthetic_only` | Where scored inputs came from. `synthetic` counts every input that isn't one of your `spec.evaluation` examples, including rows from `--examples`. |
| `attainment` | One entry per declared preference: `met`, `missed`, `not_measured`, `not_comparable` or `insufficient_samples`. |
| `failures` | Up to five failing inputs, by digest, with checker or judge feedback. |
| `quality_interval` | The paired confidence interval for the quality difference, when labels allow one. |
| `timing` | How latency was measured: passes, concurrency and sample count. |
| `development_evaluation`, `confirmation_evaluation`, `task_metric` | Metric results on development and held-out data, in runs with labeled examples. |
| `added_value_over_best_direct` | How much a multi-step or routed program adds over the best plain model substitution. |
| `input_admission` | How many inputs were supplied, generated, rejected and kept, with rejection counts by check. |
| `task_proof` | With labeled examples, how many unlabeled inputs were targeted and kept for reliability checks, and any shortfall. |
| `outcomes` (top level) | Pass or fail per input digest for each alternative and the reference. |

The report contains no endpoints or keys. It does include plans, which can contain
your prompts, so treat it like the rest of the run directory.
