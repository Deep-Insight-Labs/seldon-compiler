# How compilation works

A compile run answers one question: is there a cheaper or faster way to produce the
answers your existing LLM call produces, with evidence that quality holds? This guide
walks through the stages of a run. The [CLI reference](cli.md) has the field-level
details.

## Overview

![One compile run: inputs are split into training, development and held-out sets; search builds, screens and improves candidates on training and development data; a frozen shortlist is confirmed on the held-out set and the chosen plan is exported to seldon-runtime](images/compile-run.svg)

In simplified pseudocode, one run looks like this. Each stage is described in the
numbered sections below.

```python
def compile(reference, models, labels=None, budget):
    # 1. Build the test set
    rows = supplied_inputs or generate(reference,
        families=[ordinary, empty, ambiguous, negative, conflicting])
    train, dev, held_out = split_by_group(rows)  # held_out stays sealed

    # 2. Decide what counts as correct
    key = labels or reference_outputs(rows)
    reliable = True
    if not labels and not declared_checks_or_judge:
        if self_agreement(reference, train[:20]) < 0.95:
            reliable = False  # search continues; the run ends partial

    # 3. Generate candidates (typed plans, never executable code)
    space = dedupe([reference]
        + model_swaps(reference, candidate_models[:3])
        + deterministic_shortcuts(reference)   # copy or parse an input,
                                               # sum an earlier call's output
        + recipes_for(reference.output_schema) # span grounding, catalog linking,
    )[:64]                                     # choice, GLiNER2, chunk-and-merge

    reserve(budget, for_confirmation="up to half")
    if construction_model:
        space = dedupe(space + typed_plans(construction_model.propose()))[:64]

    # 4. Search
    for n in (32, 80, 160):                    # nested training screens
        for plan in schedule(space, train[:n]):
            history += measure(plan, train[:n])  # cached per program and input
        if labels:
            space = top(history, 8) + model_swaps + native_single_steps

    if gepa and reflection_model and reliable:
        space += gepa_refine(best_two(history))  # edits instructions only
    if reflection_model:
        space += reflect(failures_in(train))     # at most 30% of max_cost_usd
        if labels:
            space += routers(cheap, strong, train, cross_fitted=True)
    if labels:
        history += measure(contenders, dev)      # a router must beat each route
                                                 # and their mix on dev

    # 5. Select and freeze the shortlist (no held-out data yet)
    ranked = rank(history)                     # quality first; ties broken by
                                               # cost, latency, fewer calls
    shortlist = [ranked[0], best_model_swap, cheapest, fastest]  # up to 4

    # 6. Confirm on the held-out set; this never reselects
    measure(shortlist + [reference], held_out)
    timing_pass(shortlist, reference)

    # 7. Label each alternative against the reference
    for c in shortlist:
        if labels:
            ci = paired_group_bootstrap(c, reference, held_out, level=0.95)
            c.label = ("unknown" if ci is None
                       else "worse" if ci.upper < 0
                       else "not_worse")
        else:
            c.label = "not_worse" if same_inputs(c, reference) else "unknown"
    return shortlist
```

When the budget can't cover a whole screen, `schedule` picks candidates one at a
time:

```python
def next_candidate(remaining, done, usable):
    if not reliable:
        return remaining[0]                 # fixed order
    if len(done) % 5 == 4:
        return seeded_random(remaining)     # exploration
    if len(usable) < 4:
        return remaining[0]                 # warm start
    forest = fit_random_forest(features(done), outcomes(done))
    return argmax(expected_utility(forest, affordable(remaining)))
```

The sketch leaves out budgets, checkpoints, judge calibration and chunked-input
checks; those are covered below.

## The pieces

- **The original call** (the *reference*) is your existing request: up to three chat
  calls, how inputs fill them, and the JSON schema of the final output. If your
  application also runs code around those calls, you can describe the whole workflow
  as a reference program, and alternatives are then compared with that workflow's
  output.
- **A candidate** is an alternative program built from the models you list in
  `roles.candidates` and the deterministic operators the runtime provides.
- **A plan** is the data-only description of a program: its steps, the models they
  use and how data flows between them. Plans contain no executable code. The compiler
  never runs code written by a model.

## 1. Build the test set

The compiler needs realistic inputs. You either supply them with `--examples` or name a
`generation` model to write them.

**Generated inputs.** The generation model starts from a representative example input
and writes batches of new ones. Rows come in five families: ordinary, empty,
ambiguous, negative and conflicting. That way the comparison covers awkward cases as
well as easy ones. Batch sizes are planned to fit the model's output limit, and the
plan is saved before any call so a resumed run makes the same requests. Exact
duplicates are dropped. Near-duplicates are removed only when two independent checks
by the generation model agree. A smaller, faster dataset mode is also available; see
[Optional behaviors](cli.md#optional-behaviors).

**Input checks.** Every input, generated or supplied, must satisfy your input schema
and any declared `input_checks` before it can be used. An invalid generated row is
dropped and counted without affecting the rest. An invalid supplied row stops the run
before any model call, and the error names the row and check, never the content.

**Splits.** Inputs are divided into three sets:

| Set | Used for |
| --- | --- |
| Training | Screening candidates and generating improvement proposals |
| Development | With labeled examples, comparing the leading candidates and qualifying routed programs. Otherwise, checking feedback and GEPA proposals. |
| Held-out | The final comparison only. No proposal, judge calibration or routing decision ever sees it. |

Rows that share a `group` always go to the same set, so a case and its near-copy
can't sit on both sides of the split.

## 2. Decide what counts as correct

There are three ways to score an output.

**Agreement with the original (default).** The original call's output on each input
is the expected answer. A candidate passes an input when its output matches, using
the `evaluator` you chose: whole-output equality (`exact`), unordered records
(`records`) or numeric equality (`decimal`). Before relying on this, the compiler runs
the original twice on a sample of up to 20 inputs. If the two runs agree on fewer than
95% of them, the original isn't stable enough to serve as an answer key. Quality is
then marked unreliable and the run ends partial instead of declaring a winner.

**Labeled examples and a task metric.** If `spec.evaluation` contains labeled examples
and a `metric`, the labels are the answer key. Supported metrics:

- `exact_match`
- `binary_f1`
- `macro_f1`
- `set_f1`
- `field_accuracy`
- `record_f1`
- `span_f1`
- `within_tolerance`
- `mean_absolute_error`
- `value_weighted_recall`

`precision`, `recall` and `false_positive_rate` can be used as constraints. Your
labeled examples are divided into training, development and held-out roles by group.
In addition, the compiler generates unlabeled inputs to check that alternatives
complete reliably on varied data. Set a `judge` model for these runs, because those
unlabeled inputs are graded by the judge.

**Checks and judge criteria.** `spec.evaluation` can also declare deterministic checks:

- schema validity;
- item counts;
- span offsets that match the source text;
- quotations that appear verbatim;
- allowed values;
- comparison with an expected value.

It can also declare criteria for a judge model. Deterministic checks run first. The
judge grades only what they can't decide, and may answer "unresolved" instead of
guessing. The judge is calibrated before use: it grades a fixed set of outputs twice
and must agree with itself, and where labels exist it must pass known-good outputs
and fail deliberately broken ones.

## 3. Generate candidates

The candidate space holds at most 64 programs. It is built from:

- **Model substitution.** The same workflow with each call moved to a candidate
  model. For multi-call workflows, mixes of the original and a candidate are tried
  too. If you declared a reference program, its code steps and branches are kept.
- **Deterministic shortcuts.** Steps that replace a model call with code when the
  answer can be computed: copying or parsing a field, or summing values.
- **Task-shaped recipes**, chosen from the output schema:
  - span extraction with grounding back to exact source offsets;
  - entity linking against a candidate list;
  - classification with native choice models;
  - extraction with native GLiNER2 models followed by an LLM write-up.
- **Chunking.** For long inputs, the text is split into chunks that fit the model's
  context, and the results are merged. A chunked candidate is eligible only after it
  has actually run on an input that needed splitting.
- **Constructed programs.** A `construction` model can propose complete multi-step
  programs. Each proposal is validated into a typed plan, never into code.

Every candidate keeps the original workflow as a fallback for certain failures, such
as a provider outage or an output that fails the schema. Answers produced by the
fallback never count towards a candidate's quality.

## 4. Search

Candidates are screened on nested samples of the training set: 32 inputs, then 80,
then 160. With labeled examples, only the top candidates (plus plain model
substitutions) advance to larger screens, so most spending goes to promising ones.
Calls are cached per program and input, so a larger screen reuses the smaller
screen's results. When the budget can't cover every candidate, a SMAC model (from the
`search` extra) picks which to measure next, with every fifth pick random so the
search doesn't get stuck. Each round's choices are saved before it spends anything.

Then optional improvement steps run:

- **Feedback.** A `reflection` model sees a few failed training examples (never
  development or held-out data) and proposes changes to instructions, models or
  steps. The changes are measured like any other candidate. With `max_cost_usd` set,
  feedback can spend at most 30% of it.
- **Prompt refinement** with [GEPA](https://github.com/gepa-ai/gepa), if
  `preferences.gepa` is on. It edits instruction text only.
- **Routing.** With labeled examples, the compiler can build a program that decides
  per input between a cheap route and a stronger one, using simple typed features of
  the input. The routing rule is fitted on training data with cross-validation. It
  must then show on development data that it beats each route used alone, and a mix
  of the two routes in the same proportions. Otherwise it is discarded.

## 5. Select the shortlist

Selection uses search and development results only. The shortlist is saved before
any held-out input runs, and the held-out results never change it.

The original is excluded from selection, along with any candidate identical to it.
Remaining candidates are ranked within the group that was measured on the same
inputs:

- **With a quality floor**, candidates that meet your preferences are ranked by your
  objective: cost, latency or quality.
- **Without one**, ranking is quality-first. Candidates whose quality is
  statistically indistinguishable are treated as tied, and ties are broken by cost,
  then latency, then fewer model calls.

Candidates that miss your preferences come after those that meet them. Candidates
shown to be worse always come last.

The shortlist has up to four slots:

- the top-ranked candidate;
- the best direct model substitution;
- the cheapest;
- the fastest.

When one program fills more than one slot, the next candidates in the ranking take
the remaining slots.

## 6. Confirm and time

The shortlist and the original run on the held-out set. Before search, up to half of
the remaining budget was set aside for this step, so it usually finishes; if it
doesn't, the run ends partial. A timing pass then measures latency. By default it is
one parallel pass over 20 inputs, comparing the best alternative with the original.
With a latency objective or latency limits, it is three serial passes across the
shortlist, in rotating order.

## 7. Label and report

Each shortlisted alternative gets a quality label relative to the original:

| Label | Meaning |
| --- | --- |
| `not_worse` | The evidence doesn't show it is worse. With labels, the paired confidence interval for the quality difference doesn't lie entirely below zero. |
| `worse` | With labels, the whole confidence interval lies below zero. |
| `unknown` | The evidence can't support a comparison: the two weren't measured on the same inputs, the answer key or judge failed its stability checks, some inputs are unresolved, or no paired interval exists. |

When you have no labels, quality is agreement with the original. An alternative is
then labeled `not_worse` whenever its quality evidence is comparable, even if its
agreement is below 100%. Read the pass rates in the report to see how close it is.

`eligible` means a candidate can be exported. It produced real (non-fallback) answers,
its bindings are valid, all its models are configured, it didn't refuse every input,
it didn't return the same output for every input, and chunked candidates actually
ran on an input that needed splitting. Eligibility is not a quality verdict; read the labels and rates.

The report's overall `recommendation` is `none` when there are no alternatives or every
one is labeled `worse`, and `available` otherwise, including when every label is
`unknown`. `available` is not an endorsement; check the labels. See [Reading the report](report.md).

## Budgets and interruptions

- Every call is reserved against your limits before it is sent, then settled with
  the usage the provider reports.
- A call that was sent but never answered is kept as uncertain. It is never resent,
  because it may already have been charged.
- Cancelled calls, timeouts and (by default) HTTP errors are kept as uncertain too, and
  a run with an uncertain call can't be resumed.
- Resume replays recorded answers for free. Replayed timings are not counted as new
  latency measurements.
- Changing the request or model file starts a different run. Resume refuses a
  mismatch rather than mixing evidence from two configurations.
