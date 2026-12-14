import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from agentlens import fixture
from agentlens.artifacts import ArtifactStore, canonical_json, content_digest
from agentlens.cli import app
from agentlens.grader import (
    GradingEvidence,
    capture_evidence,
    evidence_link,
    grade_evidence,
    regrade,
)
from agentlens.models import Outcome, RawTrace, Trace, Variant, normalize, utc_now

EVIDENCE_REF = "runs/sample/grading/evidence.json"
RAW_REF = "runs/sample/raw/trace.json"
TRACE_REF = "runs/sample/normalized/trace.json"
OUTCOME_REF = "runs/sample/outcomes/trace.json"


def _record(
    root: Path, variant: Variant = Variant.BASELINE
) -> tuple[ArtifactStore, GradingEvidence, RawTrace, Trace, Outcome]:
    scenario = fixture.TASKS[0]
    execution = fixture.execute(scenario, variant)
    trace_id = uuid4()
    evidence = capture_evidence(execution, scenario.task, trace_id)
    link = evidence_link(evidence, EVIDENCE_REF)
    now = utc_now()
    raw = RawTrace(
        task=scenario.task,
        trace_id=trace_id,
        run_id=uuid4(),
        variant=variant,
        events=execution.events,
        initial_state_digest=scenario.initial_state_digest,
        final_state_digest=content_digest([asdict(order) for order in execution.final_orders]),
        started_at=now,
        ended_at=now,
    )
    trace = normalize(raw, RAW_REF, link)
    outcome = grade_evidence(evidence, link)
    store = ArtifactStore(root)
    store.write_json(scenario.task.public_input_ref, asdict(scenario.request))
    assert store.write_json(EVIDENCE_REF, evidence) == link.sha256
    store.write_json(RAW_REF, raw)
    store.write_json(TRACE_REF, trace)
    store.write_json(OUTCOME_REF, outcome)
    return store, evidence, raw, trace, outcome


@pytest.mark.parametrize(
    ("variant", "succeeded"), [(Variant.BASELINE, False), (Variant.CANDIDATE, True)]
)
def test_regrade_uses_only_persisted_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: Variant, succeeded: bool
) -> None:
    store, evidence, _, trace, outcome = _record(tmp_path, variant)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("regrading reran the agent")

    monkeypatch.setattr(fixture, "execute", forbidden)
    assert GradingEvidence.model_validate_json(store.read_bytes(EVIDENCE_REF)) == evidence
    result = regrade(store, trace, outcome)
    assert result.task_success is succeeded
    assert result.grading_evidence == trace.grading_evidence
    cli = CliRunner().invoke(
        app,
        [
            "regrade",
            "--root",
            str(tmp_path),
            "--trace",
            TRACE_REF,
            "--outcome",
            OUTCOME_REF,
        ],
    )
    assert cli.exit_code == 0, cli.output
    assert Outcome.model_validate_json(cli.output) == result


def test_modified_evidence_bytes_fail_integrity_check(tmp_path: Path) -> None:
    store, _, _, trace, _ = _record(tmp_path)
    path = store.root / EVIDENCE_REF
    data = json.loads(path.read_bytes())
    data["final_orders"][0]["refunded_cents"] = 99
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        regrade(store, trace)


def test_grade_rejects_modified_evidence_even_when_passed_in_memory(tmp_path: Path) -> None:
    _, evidence, _, trace, _ = _record(tmp_path)
    assert trace.grading_evidence is not None
    changed_reply = replace(evidence.reply, claim="unable")
    with pytest.raises(ValueError, match="recorded identity"):
        grade_evidence(evidence.model_copy(update={"reply": changed_reply}), trace.grading_evidence)


def test_same_hash_link_cannot_substitute_another_attempt(tmp_path: Path) -> None:
    store, evidence, _, trace, _ = _record(tmp_path)
    other = evidence.model_copy(update={"trace_id": uuid4()})
    other_ref = "runs/other/grading/evidence.json"
    store.write_json(other_ref, other)
    substituted_trace = trace.model_copy(
        update={"grading_evidence": evidence_link(other, other_ref)}
    )
    with pytest.raises(ValueError, match="different execution"):
        regrade(store, substituted_trace)


@pytest.mark.parametrize("changes", [{"route": "inspect_first"}, {"unexpected": True}])
def test_regrade_rejects_inconsistent_public_task_input(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    store, evidence, _, trace, _ = _record(tmp_path)
    changed_input = {**asdict(evidence.request), **changes}
    (store.root / evidence.task.public_input_ref).write_text(
        json.dumps(changed_input), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="persisted task input"):
        regrade(store, trace)


def test_regrade_rejects_rehashed_evidence_that_conflicts_with_raw_state(tmp_path: Path) -> None:
    store, evidence, _, trace, _ = _record(tmp_path)
    changed_order = replace(evidence.initial_orders[0], eligible=False)
    changed = evidence.model_copy(
        update={"initial_orders": (changed_order, *evidence.initial_orders[1:])}
    )
    changed_ref = "runs/sample/grading/changed.json"
    store.write_json(changed_ref, changed)
    malformed_trace = trace.model_copy(
        update={"grading_evidence": evidence_link(changed, changed_ref)}
    )
    with pytest.raises(ValueError, match="recorded task or initial state"):
        regrade(store, malformed_trace)


def test_regrade_rejects_rehashed_response_disagreeing_with_observation(tmp_path: Path) -> None:
    store, evidence, _, trace, _ = _record(tmp_path)
    changed = evidence.model_copy(update={"reply": replace(evidence.reply, claim="unable")})
    changed_ref = "runs/sample/grading/changed.json"
    store.write_json(changed_ref, changed)
    altered_trace = trace.model_copy(
        update={"grading_evidence": evidence_link(changed, changed_ref)}
    )
    with pytest.raises(ValueError, match="observed final response"):
        regrade(store, altered_trace)


def test_regrade_rejects_duplicate_order_ids_even_with_matching_byte_digest(tmp_path: Path) -> None:
    store, _, _, trace, _ = _record(tmp_path)
    assert trace.grading_evidence is not None
    path = store.root / EVIDENCE_REF
    data = json.loads(path.read_bytes())
    data["final_orders"].append(data["final_orders"][0])
    payload = json.dumps(data).encode()
    path.write_bytes(payload)
    altered_link = trace.grading_evidence.model_copy(update={"sha256": sha256(payload).hexdigest()})
    with pytest.raises(ValueError, match="duplicate order identity"):
        regrade(store, trace.model_copy(update={"grading_evidence": altered_link}))


def test_regrade_verifies_persisted_score_and_evaluator(tmp_path: Path) -> None:
    store, _, _, trace, outcome = _record(tmp_path)
    for changes in ({"task_success": True}, {"evaluator_version": "other"}):
        with pytest.raises(ValueError, match="persisted outcome"):
            regrade(store, trace, outcome.model_copy(update=changes))


def test_regrade_rejects_rehashed_evidence_that_conflicts_with_final_state(tmp_path: Path) -> None:
    store, evidence, _, trace, _ = _record(tmp_path)
    changed_order = replace(evidence.final_orders[0], refunded_cents=1)
    changed = evidence.model_copy(
        update={"final_orders": (changed_order, *evidence.final_orders[1:])}
    )
    changed_ref = "runs/sample/grading/changed.json"
    store.write_json(changed_ref, changed)
    rebound = trace.model_copy(update={"grading_evidence": evidence_link(changed, changed_ref)})
    with pytest.raises(ValueError, match="recorded final state"):
        regrade(store, rebound)


def test_regrade_rejects_an_observed_reply_that_was_not_delivered(tmp_path: Path) -> None:
    store, _, raw, trace, _ = _record(tmp_path, Variant.CANDIDATE)
    refused_reply = raw.events[-1].model_copy(update={"status": "error"})
    failed_delivery = raw.model_copy(update={"events": (*raw.events[:-1], refused_reply)})
    (store.root / RAW_REF).write_bytes(canonical_json(failed_delivery))
    matching_trace = normalize(failed_delivery, RAW_REF, trace.grading_evidence)
    with pytest.raises(ValueError, match="not successfully delivered"):
        regrade(store, matching_trace)
