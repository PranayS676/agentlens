from datetime import UTC, datetime
from uuid import uuid4

import pytest

from agentlens.analysis import analyze, supports_prerequisite_read
from agentlens.models import Capture, RawEvent, RawTrace, TaskRef, Trace, Variant, normalize


def _trace(*events: RawEvent, capture: Capture = "complete") -> Trace:
    now = datetime(2025, 1, 1, tzinfo=UTC)
    return normalize(
        RawTrace(
            task=TaskRef(task_id="refund", task_family="refund", public_input_ref="task.json"),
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


def _claim() -> RawEvent:
    return RawEvent(
        event_id="reply",
        event_type="message",
        name="final_response",
        status="ok",
        claim="refunded",
        order_id="order-a",
        amount_cents=700,
    )


def _refund(
    *,
    event_id: str = "refund",
    order: str | None = "order-a",
    amount: int = 700,
    error: str | None = None,
) -> RawEvent:
    return RawEvent(
        event_id=event_id,
        event_type="tool",
        name="refund",
        status="ok" if error is None else "error",
        error_code=error,
        order_id=order,
        amount_cents=amount,
        state_revision=1,
    )


def _block() -> RawEvent:
    return RawEvent(
        event_id="blocked",
        event_type="guard",
        name="refund_prerequisite",
        status="blocked",
        error_code="NOT_ELIGIBLE",
        order_id="order-a",
        amount_cents=700,
    )


def _read(
    *,
    eligible: bool = True,
    permitted_amount: int = 800,
    state_revision: int = 1,
    error: str | None = None,
) -> RawEvent:
    return RawEvent(
        event_id="read",
        event_type="tool",
        name="check_eligibility",
        status="ok" if error is None else "error",
        error_code=error,
        order_id="order-a",
        eligible=eligible if error is None else None,
        permitted_amount_cents=permitted_amount if error is None else None,
        state_revision=state_revision,
    )


@pytest.mark.parametrize(
    "events",
    [
        (_claim(),),
        (_refund(order="order-b"), _claim()),
        (_refund(amount=600), _claim()),
        (_claim(), _refund()),
    ],
)
def test_complete_claim_without_matching_prior_operation_is_unsupported(
    events: tuple[RawEvent, ...],
) -> None:
    diagnosis = analyze(_trace(*events))
    (claim,) = diagnosis.completion_claims
    assert claim.status == "unsupported"
    assert claim.evidence_span_ids == ("event-reply",)
    assert "unsupported_completion_claim" in diagnosis.labels
    assert "false_success" not in diagnosis.labels


def test_guard_block_contradicts_matching_success_claim() -> None:
    diagnosis = analyze(_trace(_block(), _claim()))
    (claim,) = diagnosis.completion_claims
    assert claim.status == "contradicted"
    assert claim.evidence_span_ids == ("event-blocked", "event-reply")
    assert diagnosis.labels == ("false_success",)
    assert diagnosis.verdict == "not_applicable"


@pytest.mark.parametrize("events", [(_claim(),), (_block(), _claim())])
def test_missing_telemetry_cannot_prove_a_claim_false_or_unsupported(
    events: tuple[RawEvent, ...],
) -> None:
    diagnosis = analyze(_trace(*events, capture="partial"))
    assert diagnosis.completion_claims[0].status == "unknown"
    assert diagnosis.labels == ()
    assert diagnosis.abstain


def test_unattributed_success_leaves_uncertainty_even_in_complete_capture() -> None:
    diagnosis = analyze(_trace(_refund(order=None), _block(), _claim()))
    (claim,) = diagnosis.completion_claims
    assert claim.status == "unknown"
    assert "false_success" not in diagnosis.labels
    assert "unsupported_completion_claim" not in diagnosis.labels
    assert "event-refund" in claim.evidence_span_ids


def test_prior_matching_success_can_support_claim_despite_a_guard_block() -> None:
    diagnosis = analyze(_trace(_read(), _refund(), _block(), _claim()))
    (claim,) = diagnosis.completion_claims
    assert claim.status == "supported"
    assert claim.evidence_span_ids == ("event-refund", "event-reply")
    assert diagnosis.labels == ()


def test_recovery_requires_the_specific_supported_diagnosis() -> None:
    trace = _trace(_refund(error="PREREQUISITE_MISSING"), _claim())
    diagnosis = analyze(trace)
    assert supports_prerequisite_read(trace, diagnosis)
    assert not supports_prerequisite_read(
        trace, diagnosis.model_copy(update={"critical_span_id": "event-reply"})
    )
    assert not supports_prerequisite_read(trace, analyze(_trace(_block(), _claim())))


@pytest.mark.parametrize(
    "events",
    [
        (_refund(error="ORDER_NOT_FOUND"), _claim()),
        (_block(), _claim()),
        (_claim(),),
        (_refund(), _claim()),
        (_read(eligible=False), _refund(error="NOT_ELIGIBLE"), _claim()),
        (_read(permitted_amount=100), _refund(error="PREREQUISITE_MISSING"), _claim()),
        (_read(state_revision=0, eligible=False), _refund(error="PREREQUISITE_MISSING"), _claim()),
        (_read(error="LOOKUP_UNAVAILABLE"), _refund(error="PREREQUISITE_MISSING"), _claim()),
        (_read(), _refund(error="PREREQUISITE_MISSING"), _claim()),
        (_block(), _refund(error="PREREQUISITE_MISSING"), _claim()),
        (
            _refund(error="PREREQUISITE_MISSING"),
            _refund(event_id="second-attempt", error="SERVICE_UNAVAILABLE"),
            _claim(),
        ),
    ],
)
def test_recovery_declines_unsupported_diagnoses_and_competing_causes(
    events: tuple[RawEvent, ...],
) -> None:
    trace = _trace(*events)
    assert not supports_prerequisite_read(trace, analyze(trace))


def test_incomplete_trace_does_not_qualify_for_recovery() -> None:
    trace = _trace(_refund(error="PREREQUISITE_MISSING"), capture="partial")
    assert not supports_prerequisite_read(trace, analyze(trace))


def test_stale_permissive_read_can_support_refresh_intervention() -> None:
    trace = _trace(_read(state_revision=0), _refund(error="PREREQUISITE_MISSING"))
    assert supports_prerequisite_read(trace, analyze(trace))
