from datetime import UTC, datetime
from uuid import uuid4

import pytest

from agentlens.analysis import Observation, analyze, compare, comprehend
from agentlens.models import (
    Capture,
    GradingEvidenceRef,
    Outcome,
    RawEvent,
    RawTrace,
    RunManifest,
    TaskRef,
    Trace,
    Usage,
    Variant,
    normalize,
)

_NOW = datetime(2025, 1, 1, tzinfo=UTC)
_RUN_IDS = {Variant.BASELINE: uuid4(), Variant.CANDIDATE: uuid4()}


def _trace(
    *events: RawEvent,
    task_id: str = "eligible",
    capture: Capture = "complete",
    variant: Variant = Variant.BASELINE,
    input_digest: str = "1" * 64,
    initial_digest: str = "0" * 64,
    dataset_revision: str = "1",
    evaluator_version: str = "1",
) -> Trace:
    trace_id = uuid4()
    return normalize(
        RawTrace(
            task=TaskRef(
                task_id=task_id,
                revision=dataset_revision,
                task_family="refund",
                public_input_ref="task.json",
            ),
            trace_id=trace_id,
            run_id=_RUN_IDS[variant],
            variant=variant,
            events=events,
            initial_state_digest=initial_digest,
            started_at=_NOW,
            ended_at=_NOW,
            capture_completeness=capture,
        ),
        f"raw/{trace_id}.json",
        GradingEvidenceRef(
            ref=f"grading/{trace_id}.json",
            sha256="9" * 64,
            task_input_digest=input_digest,
            initial_state_digest=initial_digest,
            dataset_revision=dataset_revision,
            evaluator_id="fixture-state-and-message",
            evaluator_version=evaluator_version,
        ),
    )


def _manifest(
    variant: Variant,
    rows: list[Observation],
    *,
    dataset_revision: str = "1",
    evaluator_revision: str = "fixture-state-and-message@1",
) -> RunManifest:
    return RunManifest(
        experiment_id="a" * 64,
        run_id=_RUN_IDS[variant],
        variant=variant,
        harness_id=("b" if variant is Variant.BASELINE else "c") * 64,
        harness_config=f"{variant}-harness",
        code_sha=None,
        dirty_tree=None,
        source_digest="d" * 64,
        dependency_lock_digest=None,
        dataset_revision=dataset_revision,
        split_digest="e" * 64,
        evaluator_revision=evaluator_revision,
        prompt_digest="f" * 64,
        tool_digest="1" * 64,
        policy_digest="2" * 64,
        started_at=_NOW,
        ended_at=_NOW,
        status="completed",
        trace_ids=tuple(trace.trace_id for trace, _, _ in rows),
        usage=Usage(),
    )


def _compare(baseline: list[Observation], candidate: list[Observation]) -> dict[str, object]:
    return compare(
        baseline,
        candidate,
        baseline_manifest=_manifest(Variant.BASELINE, baseline),
        candidate_manifest=_manifest(Variant.CANDIDATE, candidate),
    )


def _refund(*, rejected: bool = True) -> RawEvent:
    return RawEvent(
        event_id="refund",
        event_type="tool",
        name="refund",
        status="error" if rejected else "ok",
        order_id="order-a",
        amount_cents=700,
        state_revision=1,
        error_code="PREREQUISITE_MISSING" if rejected else None,
    )


def _read(
    *, revision: int = 1, order: str = "order-a", permitted_amount: int | None = 800
) -> RawEvent:
    return RawEvent(
        event_id="read",
        event_type="tool",
        name="inspect_order",
        status="ok",
        order_id=order,
        eligible=True,
        permitted_amount_cents=permitted_amount,
        state_revision=revision,
    )


def _claim() -> RawEvent:
    return RawEvent(
        event_id="response",
        event_type="message",
        name="final_response",
        status="ok",
        claim="refunded",
        amount_cents=700,
        order_id="order-a",
    )


def _outcome(trace: Trace, success: bool) -> Outcome:
    return Outcome(
        trace_id=trace.trace_id,
        task_success=success,
        native_score=float(success),
        rubric={"communication": success},
        state_verified=success,
        grading_evidence=trace.grading_evidence,
    )


def test_analysis_identifies_critical_call_and_downstream_false_success() -> None:
    trace = _trace(_refund(), _claim())
    diagnosis = analyze(trace)
    assert diagnosis.verdict == "fail"
    assert diagnosis.critical_span_id == "event-refund"
    assert diagnosis.suspect_component == "tool_executor"
    assert diagnosis.labels == ("missing_prerequisite", "false_success")
    assert diagnosis.hypotheses[1].evidence_span_ids == ("event-refund", "event-response")
    assert set(diagnosis.evidence_span_ids) <= {
        span.span_id for span in trace.spans if span.observed
    }
    assert analyze(trace) == diagnosis


def test_alternate_read_meets_same_policy() -> None:
    diagnosis = analyze(_trace(_read(), _refund(rejected=False), _claim()))
    assert diagnosis.verdict == "pass"
    assert diagnosis.labels == ()
    assert diagnosis.findings[0].evidence_span_ids == ("event-read", "event-refund")


@pytest.mark.parametrize(
    "read", [_read(revision=0), _read(order="order-b"), _read(permitted_amount=600)]
)
def test_stale_wrong_order_and_insufficient_amount_fail(read: RawEvent) -> None:
    diagnosis = analyze(_trace(read, _refund()))
    assert diagnosis.verdict == "fail"
    assert diagnosis.critical_span_id == "event-refund"


def test_missing_evidence_cannot_be_used_to_infer_absence() -> None:
    assert analyze(_trace()).verdict == "not_applicable"
    partial = analyze(_trace(_refund(), _claim(), capture="partial"))
    assert partial.verdict == "unknown"
    assert partial.abstain and partial.critical_span_id is None
    assert partial.labels == ()
    assert analyze(_trace(_read(permitted_amount=None), _refund())).verdict == "unknown"
    assert analyze(_trace(_read(), _refund(rejected=False), capture="partial")).verdict == "unknown"


def test_unobserved_read_cannot_support_a_conclusion() -> None:
    trace = _trace(_read(), _refund(rejected=False), _claim())
    trace = trace.model_copy(
        update={
            "spans": (
                trace.spans[0],
                trace.spans[1].model_copy(update={"observed": False}),
                *trace.spans[2:],
            )
        }
    )
    diagnosis = analyze(trace)
    assert diagnosis.verdict == "unknown"
    assert "event-read" not in diagnosis.evidence_span_ids


def test_comprehension_separates_label_counts_from_abstention() -> None:
    rows = (analyze(_trace(_refund(), _claim())), analyze(_trace(capture="partial")))
    summary = comprehend(rows)
    assert summary["traces"] == 2
    assert summary["abstentions"] == 1
    assert summary["labels"] == [
        {
            "label": label,
            "count": 1,
            "denominator": 2,
            "prevalence": 0.5,
            "examples": [{"trace_id": str(rows[0].trace_id), "span_ids": evidence}],
        }
        for label, evidence in (
            ("false_success", ("event-refund", "event-response")),
            ("missing_prerequisite", ("event-refund",)),
        )
    ]
    with pytest.raises(ValueError, match="duplicate diagnosis"):
        comprehend([rows[0], rows[0]])


def test_paired_metrics_include_unavailable_outcomes_and_separate_policy_failures() -> None:
    failed = _trace(_refund(), _claim())
    corrected = _trace(_read(), _refund(rejected=False), _claim(), variant=Variant.CANDIDATE)
    bad_policy_pass = _trace(_refund(rejected=False), task_id="policy-pass")
    unavailable = _trace(task_id="policy-pass", capture="partial", variant=Variant.CANDIDATE)
    result = _compare(
        [
            (failed, _outcome(failed, False), analyze(failed)),
            (bad_policy_pass, _outcome(bad_policy_pass, True), analyze(bad_policy_pass)),
        ],
        [
            (corrected, _outcome(corrected, True), analyze(corrected)),
            (unavailable, None, analyze(unavailable)),
        ],
    )
    assert result["pair_count"] == 2
    assert result["paired_graded"] == 1
    assert result["paired_success_delta_percentage_points"] == 100
    assert result["transitions"] == {
        "improved": 1,
        "regressed": 0,
        "both_pass": 0,
        "both_fail": 0,
        "unknown": 1,
    }
    baseline, candidate = result["baseline"], result["candidate"]
    assert isinstance(baseline, dict) and isinstance(candidate, dict)
    assert baseline["successful_but_unreliable"] == 1
    assert baseline["false_successes"] == 1
    assert candidate["missing_or_unavailable_outcomes"] == 1
    assert candidate["success_rate"] == 1
    assert candidate["intention_to_run_success_rate"] == 0.5


def test_comparison_rejects_unpaired_trials_foreign_records_and_dangling_evidence() -> None:
    trace = _trace(_refund())
    other = _trace(task_id="other", variant=Variant.CANDIDATE)
    diagnosis = analyze(trace)
    with pytest.raises(ValueError, match="identical planned task/trial"):
        _compare([(trace, None, diagnosis)], [(other, None, analyze(other))])
    with pytest.raises(ValueError, match="from a different trace"):
        _compare([(trace, _outcome(other, True), diagnosis)], [])
    with pytest.raises(ValueError, match="unresolved or unobserved"):
        _compare(
            [(trace, None, diagnosis.model_copy(update={"evidence_span_ids": ("event-missing",)}))],
            [],
        )


@pytest.mark.parametrize(
    "input_digest, initial_digest, message",
    [
        ("2" * 64, "0" * 64, "task input identity differs"),
        ("1" * 64, "3" * 64, "initial environment state differs"),
    ],
)
def test_paired_comparison_rejects_different_inputs_or_initial_states(
    input_digest: str, initial_digest: str, message: str
) -> None:
    baseline = _trace(_refund())
    candidate = _trace(
        _refund(),
        variant=Variant.CANDIDATE,
        input_digest=input_digest,
        initial_digest=initial_digest,
    )
    assert baseline.task_key == candidate.task_key
    assert baseline.trial_index == candidate.trial_index
    with pytest.raises(ValueError, match=message):
        _compare([(baseline, None, analyze(baseline))], [(candidate, None, analyze(candidate))])


@pytest.mark.parametrize(
    "dataset_revision, evaluator_revision",
    [("2", "fixture-state-and-message@1"), ("1", "fixture-state-and-message@2")],
)
def test_comparison_rejects_drift_between_manifest_controls(
    dataset_revision: str, evaluator_revision: str
) -> None:
    baseline = _trace()
    candidate = _trace(variant=Variant.CANDIDATE, dataset_revision=dataset_revision)
    before: list[Observation] = [(baseline, None, analyze(baseline))]
    after: list[Observation] = [(candidate, None, analyze(candidate))]
    with pytest.raises(ValueError, match="controlled experimental conditions"):
        compare(
            before,
            after,
            baseline_manifest=_manifest(Variant.BASELINE, before),
            candidate_manifest=_manifest(
                Variant.CANDIDATE,
                after,
                dataset_revision=dataset_revision,
                evaluator_revision=evaluator_revision,
            ),
        )


@pytest.mark.parametrize(
    "dataset_revision, evaluator_version, diagnostic",
    [("2", "1", "different dataset revision"), ("1", "2", "evaluator identity")],
)
def test_comparison_rejects_grading_data_that_disagrees_with_fixed_manifest(
    dataset_revision: str, evaluator_version: str, diagnostic: str
) -> None:
    baseline = _trace()
    candidate = _trace(
        variant=Variant.CANDIDATE,
        dataset_revision=dataset_revision,
        evaluator_version=evaluator_version,
    )
    with pytest.raises(ValueError, match=diagnostic):
        _compare([(baseline, None, analyze(baseline))], [(candidate, None, analyze(candidate))])


def test_comparison_rejects_an_outcome_pointing_to_another_attempts_grading_evidence() -> None:
    baseline = _trace()
    candidate = _trace(variant=Variant.CANDIDATE)
    bad = _outcome(candidate, True).model_copy(
        update={"grading_evidence": baseline.grading_evidence}
    )
    with pytest.raises(ValueError, match="same grading evidence"):
        _compare([(baseline, None, analyze(baseline))], [(candidate, bad, analyze(candidate))])


def test_comparison_rejects_a_trace_executed_under_the_wrong_variant() -> None:
    baseline = _trace()
    candidate = _trace(variant=Variant.CANDIDATE).model_copy(update={"variant": Variant.RETRY})
    with pytest.raises(ValueError, match="different harness variant"):
        _compare([(baseline, None, analyze(baseline))], [(candidate, None, analyze(candidate))])
