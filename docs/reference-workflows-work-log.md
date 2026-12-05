# Declared reference workflows

## Contract and reason

The previous reference/direct-candidate constructors rebuilt only the saved LLM
calls. That loses an application's deterministic output assembly, conditional
repair and grounding. `FunctionSpec.reference_program` records those existing
steps as a bounded data-only Plan. `seldon_runtime.contracts.reference_plan` is the
single constructor used by reference execution, direct model substitution and
runtime failure fallback.

Each saved call appears once statically, with identical ID/model/request. Branches
may skip it. Existing step/call limits apply. Generated/native reference steps,
extra paid calls, changed prompts and reference fallback are rejected. Saved-call
bindings may reference earlier deterministic steps; selected-plan validation checks
that these dominate the call. Runtime rendering uses actual intermediate values.

Absent/null programs preserve source serialization and digests. New artifacts
require runtime 0.1.1.dev4; dev1/dev2 chat and dev3 native artifacts retain their
original reader compatibility. Compiler source targets 0.1.0.dev6 with that exact
runtime dependency. No publication or hosted deployment is implied.

## Planner compatibility

`semantic-components-v7` advertises the four generic span-review operators. V2-v6
registries and default plan schemas omit them, retaining historical prompt digests.
Proposal/feedback tasks include the reference graph only when it exists and derive
v7 unless a component registry was explicitly frozen. Optional
`budgets.reference_program_registry` is validated by the shared frozen-options
reader without modifying the existing feedback-admission snapshots.

Direct comparison removes only LLM model IDs and fallback allowance before comparing
whole graphs. Existing reference kernels do not count as structural improvements.
Screening, final selection and report finalization use the same classification.

## Evidence and seams

- Runtime tests execute real contract/program validation and the interpreter with
  asynchronous provider callbacks. They verify dependent calls, escaped pointers,
  deterministic/conditional binding domination, skipped calls, exact output assembly,
  complete failure fallback and invalid source rejection without live provider calls.
- The installed runtime wheel probe runs in `python -I` outside the checkout with
  socket/DNS disabled. Its new exported-artifact fixture executes two dependent
  requests and final output assembly, while existing digest/dev1 fixtures remain.
- Compiler tests verify all model-assignment variants preserve reference graphs,
  direct classification, v7 task/registry visibility, historical registry omission,
  frozen marker rejection and context-fit deferral for an unobserved `encode_json`
  intermediate. Static context fit returns `unverifiable`; real dispatch still
  performs request admission. Resource planning retains conservative model caps.
- Source Ruff and focused historical prompt/frozen-options tests run locally.
  Whole suites and final installed-wheel checks are recorded in the parent plan's
  work log after the coordinated operator changes settle.

No paid provider qualification, package publication, CI deployment, or demo benchmark
result is established by these tests.

## Local qualification, 2026-12-06

- Runtime default suite from its checkout: **295 passed, 1 skipped, 3 deselected**.
  Optional real pinned GLiNER weights and distribution rebuild lanes were not run.
- Compiler suite excluding `test_package_boundary.py`: **415 passed**. A subsequent
  new genuine exporter/fresh-process regression passed with the other reference
  cases (**8 passed**).
- Non-editable dev6 compiler/dev4 runtime wheels installed in
  `/tmp/seldon-reference-env`; from `/tmp`, installed boundary/reference/proposal/
  feedback checks: **28 passed**. Prior GEPA failures were missing search extras;
  installing pinned `gepa==0.1.4` resolved the affected checks.
- Installed runtime `python -I tests/wheel_probe.py ...`: **25 modules, 5 plan
  versions, 2 frozen spec digests**, original artifact and new two-call reference
  artifact executed with socket/DNS disabled. No checkout import path was supplied.
- Ruff checks of changed Python files, both repositories' `git diff --check`, and
  pinned artifact-schema generation `--check`: passed.

These were local uncommitted source/wheel checks on the existing branches, not
release or deployment acceptance. The runtime semantic operator tests were owned
by the coordinated operator change; their default-suite evidence is included above.

## Independent review corrections

A reviewed candidate reused an original call ID for a later deterministic step.
Validation chose that latest producer, while rendering's older call-alias map
shadowed it. Execution now publishes every visited step into the same chronological
producer map. Regressions cover deterministic-over-call and later call-over-kernel
bindings, including conditional paths. Historical no-reference execution is unchanged.

Explicit v5/v6 component-registry feedback envelopes previously omitted primitive
prices even when a prices argument was supplied. Only v7 forwards that argument
on the new branch; a frozen pre-change v6/custom-choice payload digest protects
compatibility. The old registry_version branch retains its historical forwarding.
Unknown reference-registry markers now reject in optimizer_contract before dispatch.

After the independent-review fixes, the complete default runtime suite passed
**301 tests** (1 skipped, 3 deselected); the compiler source suite excluding its
installed-package boundary passed **418 tests**. Rebuilt non-editable dev4/dev6
wheels passed **22 installed runtime reference tests** and **13 installed compiler
boundary/reference tests**. The network-denied runtime probe again passed.

## Inherited conditional nomination correction (dev7)

A full hosted rehearsal found that new-routing qualification was applied to all
v5 plans, including the source graph and faithful direct model assignments. The
route-baseline lookup correctly could not identify two unconditional routing
comparators for the customer's existing workflow, but the caller incorrectly used
that as a reason to discard the direct baseline.

`conditional_qualification.requires_qualification(plan, spec)` now nominates only
v5 plans whose control differs from the source. Its shared
`inherits_reference_control(plan, reference)` compares the entire plan while
ignoring fallback and learned model/prompt/messages/instruction_mode/output_schema
fields. It retains operations, call/step identities, input bindings, configuration,
predicates, edges, deterministic schemas/kernels and limits. `is_direct` remains
stricter; prompt tuning is not reported as direct model substitution. Ordinary
quality/cost/failure selection is unchanged, and no new routing gain is attached
to inherited control.

Regression coverage uses the real conditional qualifier to reject a changed gate,
retains unchanged/model-only/prompt-tuned graph evidence, checks other control and
kernel mutations, and verifies ordinary quality rejection. A complete public
HTTP/SQLite compile fixture freezes an explicit v5 source, measures both routes and
models, retains an eligible faithful model substitution, exports that measured
alternative through the public exporter and executes its artifact in a fresh
installed-runtime process on both branches. External models are replaced only by
a local HTTP fixture; authorization/budget accounting and the compiler lifecycle
remain real. Runtime 0.1.1.dev4 is unchanged. Independent private route/repository/export/serve rehearsal and installed-package
qualification precede publication.

Dev7 local qualification: the complete suite against a non-editable provisional
dev7 wheel and published runtime dev4 passed **428 tests** from outside the
checkout. The seven focused cases also pass after adding explicit cost-floor and
call-budget assertions. Independent private PG/Redis lifecycle rehearsal confirmed
create/preview/compile/export/activate/immutable-serving/deletion using the shared
helper, with external providers and enqueue delivery replaced at supported seams.
No paid provider qualification or production deployment is implied.
