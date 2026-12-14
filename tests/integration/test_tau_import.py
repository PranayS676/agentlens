"""Exercise the real offline import and inspection command with fictional data."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agentlens.artifacts import ArtifactStore
from agentlens.cli import app

runner = CliRunner()
COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"
BINDING = "e73f190f6820db05b0baa8472505f4676d3c40114bae0fe93f5fbd56d8321bf3"


def _results() -> dict[str, Any]:
    conditions = {"max_steps": 20}
    return {
        "timestamp": "2026-01-01T12:00:00",
        "info": {
            "git_commit": COMMIT,
            "language": "en",
            "environment_info": {"domain_name": "retail"},
            "communicate_scoring": {"scorer": "substring", "judge": None},
            "benchmark": {
                "benchmark_version": "text-v1",
                "frame_revision": "regional-release-data-v16",
                "binding_revision": BINDING,
                "language": "en",
                "domain": "retail",
                "canonical_task_ids": ["synthetic-a"],
                "selected_task_ids": ["synthetic-a"],
                "trials": [0],
                "conditions": conditions,
                "condition_fingerprint": sha256(
                    json.dumps(conditions, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            },
        },
        "tasks": [
            {
                "id": "synthetic-a",
                "user_scenario": {"instructions": "fictional hidden scenario"},
                "evaluation_criteria": {
                    "reward_basis": ["DB"],
                    "actions": [
                        {
                            "action_id": "reference",
                            "name": "fictional_expected_action",
                            "arguments": {"hidden": "fictional reference answer"},
                        }
                    ],
                },
            }
        ],
        "simulations": [
            {
                "id": "example-attempt",
                "task_id": "synthetic-a",
                "mode": "half_duplex",
                "trial": 0,
                "seed": 19,
                "start_time": "2026-01-01T12:00:00",
                "end_time": "2026-01-01T12:00:03",
                "duration": 3.0,
                "termination_reason": "agent_stop",
                "messages": [
                    {"role": "system", "content": "fictional private system prompt"},
                    {"role": "user", "content": "fictional user question"},
                    {
                        "role": "assistant",
                        "content": "fictional response",
                        "raw_data": {"private_note": "fictional judge note"},
                    },
                ],
                "reward_info": {
                    "reward": 1,
                    "reward_basis": ["DB"],
                    "db_check": {"db_match": True, "db_reward": 1},
                },
            }
        ],
    }


def _source(path: Path, data: object) -> bytes:
    payload = b"\xef\xbb\xbf" + json.dumps(data, indent=1).encode() + b"\r\n"
    path.write_bytes(payload)
    return payload


def _run(source: Path, output: Path, *extra: str) -> Any:
    return runner.invoke(
        app,
        [
            "import-tau",
            "--source",
            str(source),
            "--output",
            str(output),
            "--source-kind",
            "synthetic",
            "--task",
            "synthetic-a",
            *extra,
        ],
    )


def test_cli_preserves_raw_bytes_and_keeps_views_separate(tmp_path: Path) -> None:
    source, output = tmp_path / "results.json", tmp_path / "artifacts"
    payload = _source(source, _results())
    result = _run(source, output, "--expected-sha256", sha256(payload).hexdigest())
    assert result.exit_code == 0, result.output
    receipt = json.loads(result.output)
    import_id = receipt["import_id"]
    item = receipt["traces"][0]
    trace_id = item["trace_id"]
    store = ArtifactStore(output)
    analysis = json.loads(store.read_bytes(item["trace_ref"]))
    assert analysis["source_pointer"] == "/simulations/0"
    assert analysis["started_at"]["utc"] is None
    assert analysis["capture_completeness"] == "unknown"
    assert store.read_bytes(analysis["source_ref"]) == payload
    tasks = json.loads(store.read_bytes(receipt["task_manifest_ref"]))
    assert tasks["tasks"][0]["task_family"] is None
    assert tasks["provenance"]["producer_authenticated"] is False
    assert tasks["provenance"]["source_sha256"] == sha256(payload).hexdigest()
    grade = json.loads(store.read_bytes(f"protected/imports/{import_id}/grades/{trace_id}.json"))
    assert grade["native_reward"] == 1
    assert grade["termination"] == "agent_stop"
    assert grade["source_pointer"] == "/simulations/0/reward_info"
    assert "fictional hidden scenario" not in json.dumps(tasks)
    assert "fictional reference answer" not in json.dumps(tasks)
    assert "fictional private system prompt" not in json.dumps(analysis)

    view = runner.invoke(
        app,
        [
            "inspect-tau",
            "--root",
            str(output),
            "--import-id",
            import_id,
            "--view",
            "harness",
            "--trace-id",
            trace_id,
        ],
    )
    assert view.exit_code == 0, view.output
    assert json.loads(view.output)["trace_id"] == trace_id
    assert all(
        forbidden not in view.output
        for forbidden in (
            "fictional",
            "protected",
            "reward",
            "system",
            "native_attempt_id",
            "source",
        )
    )


def test_duplicate_reexport_reuses_attempt_id_and_retry_gets_a_new_one(tmp_path: Path) -> None:
    source, output = tmp_path / "results.json", tmp_path / "artifacts"
    data = _results()
    _source(source, data)
    first = _run(source, output)
    duplicate = _run(source, output)
    assert first.exit_code == duplicate.exit_code == 0
    assert first.output == duplicate.output
    first_index = json.loads(first.output)
    source.write_bytes(json.dumps(data, separators=(",", ":")).encode())
    reexport = _run(source, output)
    assert reexport.exit_code == 0, reexport.output
    second_index = json.loads(reexport.output)
    assert first_index["import_id"] != second_index["import_id"]
    assert first_index["traces"][0]["trace_id"] == second_index["traces"][0]["trace_id"]

    data["simulations"][0]["id"] = "example-attempt-retry"
    _source(source, data)
    retry = _run(source, output)
    assert retry.exit_code == 0, retry.output
    assert json.loads(retry.output)["traces"][0]["trace_id"] != first_index["traces"][0]["trace_id"]


def test_conflicting_native_identity_cannot_overwrite_original_evidence(tmp_path: Path) -> None:
    source, output = tmp_path / "results.json", tmp_path / "artifacts"
    data = _results()
    payload = _source(source, data)
    first = _run(source, output)
    assert first.exit_code == 0, first.output
    data["simulations"][0]["seed"] = 100
    _source(source, data)
    conflict = _run(source, output)
    assert conflict.exit_code == 1
    assert "identity has different content" in conflict.output
    assert (
        ArtifactStore(output).read_bytes(f"protected/raw/{sha256(payload).hexdigest()}.json")
        == payload
    )
    assert len(list((ArtifactStore(output).root / "analysis/imports").iterdir())) == 1


@pytest.mark.parametrize(
    ("mutation", "diagnostic"),
    [
        ("voice", "half-duplex"),
        ("historical", "commit"),
        ("directory", "directory"),
        ("wrong_binding", "approved Tau text pin"),
        ("duplicate_attempt", "duplicate native attempt"),
        ("wrong_allowlist", "authorized development scope"),
    ],
)
def test_refuses_incompatible_sources_before_writing(
    tmp_path: Path, mutation: str, diagnostic: str
) -> None:
    source, output = tmp_path / "results.json", tmp_path / "artifacts"
    data = _results()
    if mutation == "voice":
        data["simulations"][0]["mode"] = "full_duplex"
    elif mutation == "historical":
        data["info"]["git_commit"] = "a" * 40
    elif mutation == "directory":
        data["simulation_index"] = []
    elif mutation == "wrong_binding":
        data["info"]["benchmark"]["binding_revision"] = "c" * 64
    elif mutation == "duplicate_attempt":
        data["simulations"].append(data["simulations"][0])
    elif mutation == "wrong_allowlist":
        data["simulations"][0]["task_id"] = "out-of-scope"
    _source(source, data)
    result = _run(source, output)
    assert result.exit_code == 1
    assert diagnostic in result.output
    assert not output.exists()


def test_refuses_duplicate_json_members_and_unexpected_digest(tmp_path: Path) -> None:
    source, output = tmp_path / "results.json", tmp_path / "artifacts"
    source.write_text('{"info": {}, "info": {}}', encoding="utf-8")
    duplicate = _run(source, output)
    assert duplicate.exit_code == 1
    assert "duplicate JSON member" in duplicate.output
    _source(source, _results())
    checksum = _run(source, output, "--expected-sha256", "0" * 64)
    assert checksum.exit_code == 1
    assert "SHA-256" in checksum.output
    assert not output.exists()


def test_harness_inspection_reads_only_the_harness_tree(tmp_path: Path) -> None:
    source, output = tmp_path / "results.json", tmp_path / "artifacts"
    _source(source, _results())
    result = _run(source, output)
    assert result.exit_code == 0, result.output
    receipt = json.loads(result.output)
    view_root = tmp_path / "only-observations"
    original, view_store = ArtifactStore(output), ArtifactStore(view_root)
    base = f"harness/imports/{receipt['import_id']}"
    for name in ("index.json", f"{receipt['traces'][0]['trace_id']}.json"):
        ref = f"{base}/{name}"
        view_store.write_bytes(ref, original.read_bytes(ref))
    view = runner.invoke(
        app,
        [
            "inspect-tau",
            "--root",
            str(view_root),
            "--import-id",
            receipt["import_id"],
            "--view",
            "harness",
            "--trace-id",
            receipt["traces"][0]["trace_id"],
        ],
    )
    assert view.exit_code == 0, view.output
    assert "protected" not in view.output
    assert sorted(item.name for item in view_root.iterdir()) == ["harness"]


def test_execution_error_preserves_absent_grade_and_capture(tmp_path: Path) -> None:
    source, output = tmp_path / "results.json", tmp_path / "artifacts"
    data = _results()
    attempt = data["simulations"][0]
    attempt.update(termination_reason="infrastructure_error", messages=None, reward_info=None)
    _source(source, data)
    result = _run(source, output)
    assert result.exit_code == 0, result.output
    index = json.loads(result.output)
    item = index["traces"][0]
    store = ArtifactStore(output)
    trace = json.loads(store.read_bytes(item["trace_ref"]))
    assert trace["termination"] == "execution_error"
    assert trace["native_termination"] == "infrastructure_error"
    assert trace["capture_completeness"] == "partial"
    grade_ref = f"protected/imports/{index['import_id']}/grades/{item['trace_id']}.json"
    grade = json.loads(store.read_bytes(grade_ref))
    assert grade["availability"] == "absent"
    assert grade["native_reward"] is None


def test_analysis_inspection_rejects_a_trace_from_a_different_export(tmp_path: Path) -> None:
    source, output = tmp_path / "results.json", tmp_path / "artifacts"
    data = _results()
    _source(source, data)
    first = _run(source, output)
    assert first.exit_code == 0, first.output
    source.write_text(json.dumps(data), encoding="utf-8")
    second = _run(source, output)
    assert second.exit_code == 0, second.output
    one, two = json.loads(first.output), json.loads(second.output)
    assert one["source_sha256"] != two["source_sha256"]
    first_trace = one["traces"][0]
    second_trace = two["traces"][0]
    assert first_trace["trace_id"] == second_trace["trace_id"]
    store = ArtifactStore(output)
    (store.root / first_trace["trace_ref"]).write_bytes(store.read_bytes(second_trace["trace_ref"]))
    result = runner.invoke(
        app,
        [
            "inspect-tau",
            "--root",
            str(output),
            "--import-id",
            one["import_id"],
            "--trace-id",
            first_trace["trace_id"],
        ],
    )
    assert result.exit_code == 1
    assert "missing or invalid" in result.output
