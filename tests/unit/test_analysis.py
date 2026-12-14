from datetime import UTC, datetime
from uuid import uuid4

import pytest

from agentlens.analysis import analyze, compare, comprehend
from agentlens.models import (
    Capture,
    Outcome,
    RawEvent,
    RawTrace,
    TaskRef,
    Trace,
    Variant,
    normalize,
)


def _trace(*events: RawEvent, task_id: str = "eligible", capture: Capture = "complete") -> Trace:
    now = datetime(2025, 1, 1, tzinfo=UTC)
    return normalize(
        RawTrace(
            task=TaskRef(task_id=task_id, task_family="refund", public_input_ref="task.json"),
            trace_id=uuid4(),
            run_id=uuid4(),
            variant=Variant.BASELINE,
            events=events,
            initial_state_digest="0" * 64,
            started_at=now,
            ended_at=now,
            capture_completeness=capture,
        ),
        "raw/attempt.json",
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
    corrected = _trace(_read(), _refund(rejected=False), _claim())
    bad_policy_pass = _trace(_refund(rejected=False), task_id="policy-pass")
    unavailable = _trace(task_id="policy-pass", capture="partial")
    result = compare(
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
    other = _trace(task_id="other")
    diagnosis = analyze(trace)
    with pytest.raises(ValueError, match="identical planned task/trial"):
        compare([(trace, None, diagnosis)], [(other, None, analyze(other))])
    with pytest.raises(ValueError, match="from a different trace"):
        compare([(trace, _outcome(other, True), diagnosis)], [])
    with pytest.raises(ValueError, match="unresolved or unobserved"):
        compare(
            [(trace, None, diagnosis.model_copy(update={"evidence_span_ids": ("event-missing",)}))],
            [],
        )
