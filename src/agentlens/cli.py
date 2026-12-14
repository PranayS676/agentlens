"""AgentLens command line."""

from pathlib import Path
from typing import Annotated

import typer

from .demo import run_demo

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
