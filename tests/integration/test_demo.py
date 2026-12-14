import json
from hashlib import sha256
from pathlib import Path
from typing import Any

from pytest import MonkeyPatch
from typer.testing import CliRunner

from agentlens import demo as demo_module
from agentlens.artifacts import ArtifactStore
from agentlens.cli import app

runner = CliRunner()


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_cli_demo_runs_four_arms_and_links_evidence(tmp_path: Path) -> None:
    target = tmp_path / "runs"
    result = runner.invoke(app, ["demo", "--output", str(target)])
    assert result.exit_code == 0, result.output
    (root,) = target.iterdir()
    root = ArtifactStore(root).root
    report = _read(root / "reports/report.json")
    assert report["fixture"] is True
    assert set(report["runs"]) == {"baseline", "candidate", "retry", "targeted"}
    baseline, candidate = (report["metrics"][arm] for arm in ("baseline", "candidate"))
    assert (baseline["succeeded"], candidate["succeeded"]) == (2, 3)
    assert (baseline["policy_violations"], candidate["policy_violations"]) == (1, 0)
    assert report["metrics"]["transitions"]["improved"] == 1
    assert report["metrics"]["transitions"]["regressed"] == 0
    recovery = _read(root / report["recovery_ref"])
    intervention = _read(root / recovery["intervention_ref"])
    diagnosis = _read(root / intervention["diagnosis_ref"])
    original, ordinary, targeted = (
        _read(root / recovery[arm]["trace_ref"]) for arm in ("baseline", "control", "targeted")
    )
    critical = next(
        span for span in original["spans"] if span["span_id"] == diagnosis["critical_span_id"]
    )
    assert critical["event"]["error_code"] == "PREREQUISITE_MISSING"
    assert ordinary["parent_trace_id"] == targeted["parent_trace_id"] == original["trace_id"]
    assert len({ordinary["trace_id"], targeted["trace_id"], original["trace_id"]}) == 3
    assert (
        len({recovery[arm]["initial_state_digest"] for arm in ("baseline", "control", "targeted")})
        == 1
    )
    assert recovery["control"]["tool_calls"] == recovery["baseline"]["tool_calls"]
    assert recovery["targeted"]["tool_calls"] == recovery["control"]["tool_calls"] + 1
    assert recovery["control"]["simulated_state_changes"] == []
    assert len(recovery["targeted"]["simulated_state_changes"]) == 1
    assert recovery["control"]["task_success"] is False
    assert recovery["targeted"]["task_success"] is True
    manifest = _read(root / report["runs"]["candidate"])
    assert manifest["harness_id"] != _read(root / report["runs"]["targeted"])["harness_id"]
    assert manifest["usage"]["input_tokens"] is None
    markdown = (root / "reports/report.md").read_text(encoding="utf-8")
    assert "Synthetic" in markdown
    checksums = _read(root / "checksums.json")["sha256"]
    for path in root.rglob("*"):
        if path.is_file() and path.name != "checksums.json":
            assert (
                checksums[path.relative_to(root).as_posix()]
                == sha256(path.read_bytes()).hexdigest()
            )


def test_reusing_output_creates_a_new_run_without_altering_the_first(tmp_path: Path) -> None:
    commands = ["demo", "--output", str(tmp_path)]
    first = runner.invoke(app, commands)
    assert first.exit_code == 0, first.output
    (first_root,) = tmp_path.iterdir()
    evidence_root = ArtifactStore(first_root).root
    original = {item: item.read_bytes() for item in evidence_root.rglob("*") if item.is_file()}
    second = runner.invoke(app, commands)
    assert second.exit_code == 0, second.output
    (second_root,) = set(tmp_path.iterdir()) - {first_root}
    assert all(item.read_bytes() == old for item, old in original.items())
    first_report = _read(first_root / "reports/report.json")
    second_report = _read(second_root / "reports/report.json")
    assert first_report["experiment_id"] == second_report["experiment_id"]
    assert first_report["runs"] != second_report["runs"]


def test_invalid_output_has_a_nonzero_exit_status(tmp_path: Path) -> None:
    file = tmp_path / "file"
    file.touch()
    assert runner.invoke(app, ["demo", "--output", str(file)]).exit_code != 0


def test_each_execution_can_be_regraded_without_the_agent(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    result = runner.invoke(app, ["demo", "--output", str(tmp_path)])
    assert result.exit_code == 0, result.output
    (root,) = tmp_path.iterdir()
    store = ArtifactStore(root)
    report = _read(store.root / "reports/report.json")

    def unexpected_execution(*args: object, **kwargs: object) -> None:
        raise AssertionError("offline regrading must not run the agent")

    monkeypatch.setattr(demo_module, "execute", unexpected_execution)
    regraded = 0
    for manifest_ref in report["runs"].values():
        manifest = _read(store.root / manifest_ref)
        prefix = Path(manifest_ref).parent.as_posix()
        for trace_id in manifest["trace_ids"]:
            trace_ref = f"{prefix}/normalized/{trace_id}.json"
            outcome_ref = f"{prefix}/outcomes/{trace_id}.json"
            trace = _read(store.root / trace_ref)
            outcome = _read(store.root / outcome_ref)
            evidence_ref = trace["grading_evidence"]["ref"]
            assert outcome["grading_evidence"] == trace["grading_evidence"]
            assert _read(store.root / evidence_ref)["trace_id"] == trace_id
            recomputed = runner.invoke(
                app,
                [
                    "regrade",
                    "--root",
                    str(root),
                    "--trace",
                    trace_ref,
                    "--outcome",
                    outcome_ref,
                ],
            )
            assert recomputed.exit_code == 0, recomputed.output
            assert json.loads(recomputed.output) == outcome
            regraded += 1
    assert regraded == 8
