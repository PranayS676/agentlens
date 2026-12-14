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

## Validate

```sh
uv run --offline pytest
uv run --offline ruff check .
uv run --offline ruff format --check .
uv run --offline mypy
```
