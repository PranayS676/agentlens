"""AgentLens command line."""

from pathlib import Path
from typing import Annotated

import typer

from .artifacts import ArtifactStore
from .demo import run_demo
from .grader import regrade
from .models import Outcome, Trace

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """Inspect reproducible offline agent evaluations."""


@app.command()
def demo(
    output: Annotated[Path, typer.Option(file_okay=False, help="Directory for new demo runs.")],
) -> None:
    """Run the fictional order-support comparison."""
    try:
        report = run_demo(output)
    except (OSError, ValueError) as exc:
        typer.echo(f"Demo failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Synthetic demo report: {report}")


@app.command("regrade")
def regrade_command(
    root: Annotated[
        Path, typer.Option(exists=True, file_okay=False, help="One demo run directory.")
    ],
    trace: Annotated[
        str, typer.Option(help="Normalized trace reference relative to the run root.")
    ],
    outcome: Annotated[
        str | None, typer.Option(help="Optional outcome reference to verify against the new grade.")
    ] = None,
) -> None:
    """Recompute one independent grade from recorded evidence."""
    try:
        store = ArtifactStore(root)
        stored_trace = Trace.model_validate_json(store.read_bytes(trace))
        stored_outcome = (
            Outcome.model_validate_json(store.read_bytes(outcome)) if outcome is not None else None
        )
        result = regrade(store, stored_trace, stored_outcome)
    except (OSError, ValueError) as exc:
        typer.echo(f"Regrade failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(result.model_dump_json())
