# AgentLens

AgentLens runs an offline order-support simulation and records how an agent's tool use affects task completion. The demo compares a scripted baseline with a prerequisite guard. It also reruns the original failure from clean state, once unchanged and once with a targeted eligibility check.

## Run the demo

Install Python 3.12 and uv, then run these commands from the repository root. Dependency setup may download packages. The demo and validation run locally without credentials.

```sh
uv sync --locked
uv run --offline agentlens --help
uv run --offline agentlens demo --output artifacts/demo
```

Open the printed Markdown report. Its adjacent JSON report links the run manifests, paired task outcomes, failure summaries, candidate metadata and recovery record. The recovery record links the original and both reruns to their normalized traces. Each normalized trace points to its original events. Each invocation creates a separate folder with its own checksums.

The cases and all refund operations are fictional. The report gives independent state-and-response grades and separate prerequisite verdicts. The demo measures fixture outcomes and tool calls. It does not estimate model cost or real-world agent performance.

## Recompute an independent grade

Open the recovery record linked from the Markdown report and copy an attempt's
`trace_ref` and `outcome_ref`. Use the generated `fixture-…` directory as the root.

```sh
uv run --offline agentlens regrade --root "fixture-directory" --trace "trace-ref" --outcome "outcome-ref"
```

The command uses the recorded task input, initial and final ledger, and final
response without running the agent. It verifies the evidence against its
recorded digest and rejects inconsistencies with the execution record or the
supplied outcome. The grading snapshots are evaluator output. The simulated
agent receives only its public request and observations returned by its tools.

Keep artifacts on a trusted local filesystem. Checksums detect changes to
linked files but provide no authentication if someone can rewrite the whole
record. Evaluator isolation in this demo is an in-process interface boundary.

## Import a Tau text export offline

Use a monolithic Tau-Bench 2.0.0 `Results` JSON export from the English retail
`text-v1` cell at commit `989d3285ae669e49503324bdb9981bf14fccedeb`. The importer
requires explicitly allowlisted development task IDs and runs without Tau
installed. Use `--source-kind synthetic` for fictional exports.
Keep native datasets and results outside version control.

```sh
uv run --offline agentlens import-tau --source "local-results.json" --output artifacts/tau --source-kind native_export --task "development-task-id"
uv run --offline agentlens inspect-tau --root artifacts/tau --import-id "id-from-import"
uv run --offline agentlens inspect-tau --root artifacts/tau --import-id "id-from-import" --view harness --trace-id "uuid-from-import"
```

Use `--task` once for each authorized ID. The importer compares recorded
benchmark metadata to the pinned cell and validates an optional
`--expected-sha256` against the actual bytes. These checks establish consistency with the pin.
Producer identity remains unverified. The operator declares the development scope and
source kind. Use an export whose selected tasks all fit that scope. Older
releases and voice or directory bundles are rejected. If the native evaluator
mode is absent, it remains unknown.

The output separates protected exact source bytes and native evaluations,
analysis metadata with source pointers, and a payload-free harness view.
Ambiguous tool links and missing execution, usage, or timing stay unknown.
The importer uses immutable artifact writes and gives repeated native
attempts stable identities. A changed record with the same native identity
is refused. A retry needs a distinct native identity.

The directory layout is a logical boundary on a trusted local filesystem.
Do not share the import root with an untrusted harness. Mount only the
approved observation view under a separate runtime identity when enforceable
isolation is required. The structural harness view supports offline inspection.

## Validate

```sh
uv run --offline pytest
uv run --offline ruff check .
uv run --offline ruff format --check .
uv run --offline mypy
```
