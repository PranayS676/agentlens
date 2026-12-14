"""AgentLens command line."""

import re
from pathlib import Path
from typing import Annotated
from uuid import UUID

import typer
from pydantic import ValidationError

from .artifacts import ArtifactStore
from .demo import run_demo
from .grader import regrade
from .models import Outcome, Trace
from .tau_ingest import HarnessAttempt, HarnessIndex, ImportIndex, ingest_tau_text
from .tau_provenance import ImportDeclaration
from .trace_contracts import TraceRecord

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


@app.command("import-tau")
def import_tau_command(
    source: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Pinned native Results JSON file.")
    ],
    output: Annotated[Path, typer.Option(file_okay=False, help="Local artifact directory.")],
    source_kind: Annotated[str, typer.Option(help="Declare native_export or synthetic.")],
    task: Annotated[
        list[str], typer.Option(help="Authorized development task ID. Repeat as needed.")
    ],
    expected_sha256: Annotated[
        str | None, typer.Option(help="Optional expected digest of the input bytes.")
    ] = None,
) -> None:
    """Import Tau text evidence without executing the benchmark."""
    try:
        declaration = ImportDeclaration.model_validate(
            {
                "source_kind": source_kind,
                "task_ids": tuple(task),
                "expected_source_sha256": expected_sha256.lower()
                if expected_sha256 is not None
                else None,
            }
        )
        index = ingest_tau_text(source, output, declaration)
    except ValidationError:
        typer.echo("Import failed: invalid import declaration or record schema.", err=True)
        raise typer.Exit(code=1) from None
    except OSError:
        typer.echo("Import failed: could not read or publish an artifact.", err=True)
        raise typer.Exit(code=1) from None
    except ValueError as exc:
        typer.echo(f"Import failed: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(index.model_dump_json())


@app.command("inspect-tau")
def inspect_tau_command(
    root: Annotated[
        Path, typer.Option(exists=True, file_okay=False, help="Directory used for import.")
    ],
    import_id: Annotated[str, typer.Option(help="Import ID printed by import-tau.")],
    view: Annotated[
        str, typer.Option(help="Read the analysis or harness projection.")
    ] = "analysis",
    trace_id: Annotated[
        UUID | None, typer.Option(help="Optional attempt ID. Defaults to the import index.")
    ] = None,
) -> None:
    """Inspect a completed import's analysis or harness view."""
    if view not in {"analysis", "harness"} or not re.fullmatch(r"[0-9a-f]{64}", import_id):
        typer.echo("Inspection requires an import digest and view analysis or harness.", err=True)
        raise typer.Exit(code=1)
    try:
        store = ArtifactStore(root)
        if view == "analysis":
            base = f"analysis/imports/{import_id}"
            completed = ImportIndex.model_validate_json(store.read_bytes(f"{base}/index.json"))
            if completed.import_id != import_id:
                raise ValueError("receipt identity mismatch")
            if trace_id is None:
                typer.echo(completed.model_dump_json())
            else:
                ref = f"{base}/traces/{trace_id}.json"
                if not any(
                    entry.trace_id == trace_id and entry.trace_ref == ref
                    for entry in completed.traces
                ):
                    raise ValueError("attempt is outside the completed import")
                trace = TraceRecord.model_validate_json(store.read_bytes(ref))
                if (
                    trace.trace_id != trace_id
                    or trace.source_sha256 != completed.source_sha256
                    or trace.source_ref != f"protected/raw/{completed.source_sha256}.json"
                ):
                    raise ValueError("trace identity or source mismatch")
                typer.echo(trace.model_dump_json())
        else:
            base = f"harness/imports/{import_id}"
            index = HarnessIndex.model_validate_json(store.read_bytes(f"{base}/index.json"))
            if trace_id is None:
                typer.echo(index.model_dump_json())
            else:
                if trace_id not in index.trace_ids:
                    raise ValueError("attempt is outside the completed harness view")
                attempt = HarnessAttempt.model_validate_json(
                    store.read_bytes(f"{base}/{trace_id}.json")
                )
                if attempt.trace_id != trace_id:
                    raise ValueError("observation identity mismatch")
                typer.echo(attempt.model_dump_json())
    except (OSError, ValueError):
        typer.echo("Inspection failed: import or requested view is missing or invalid.", err=True)
        raise typer.Exit(code=1) from None
