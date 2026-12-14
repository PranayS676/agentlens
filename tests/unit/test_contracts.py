import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agentlens.models import (
    GradingEvidenceRef,
    RawEvent,
    RawTrace,
    TaskRef,
    Trace,
    Variant,
    normalize,
)


def _raw() -> RawTrace:
    now = datetime.now(UTC)
    return RawTrace(
        task=TaskRef(
            task_id="refund", task_family="refund", public_input_ref="fixtures/refund.json"
        ),
        trace_id=uuid4(),
        run_id=uuid4(),
        variant=Variant.BASELINE,
        initial_state_digest="a" * 64,
        started_at=now,
        ended_at=now,
        events=(
            RawEvent(
                event_id="e1",
                event_type="tool",
                name="refund",
                status="error",
                order_id="order-1",
                error_code="PREREQUISITE_MISSING",
            ),
        ),
    )


def test_canonical_trace_round_trips_and_preserves_observed_event() -> None:
    raw = _raw()
    assert RawTrace.model_validate_json(raw.model_dump_json()) == raw
    trace = normalize(raw, "raw/source.json")
    assert Trace.model_validate_json(trace.model_dump_json()) == trace
    assert trace.task_key == "fixture@1/retail/refund"
    root, tool_span = trace.spans
    assert not root.observed
    assert tool_span.observed
    assert tool_span.parent_span_id == root.span_id
    assert tool_span.event == raw.events[0]
    assert tool_span.tool_call_id == raw.events[0].event_id
    assert tool_span.output_ref == trace.raw_artifact_ref
    assert tool_span.metrics.input_tokens is None


@pytest.mark.parametrize("field,value", [("status", "broken"), ("trace_id", "bad-uuid")])
def test_rejects_invalid_status_and_id(field: str, value: str) -> None:
    trace = normalize(_raw(), "raw/source.json").model_dump(mode="json")
    trace[field] = value
    with pytest.raises(ValidationError):
        Trace.model_validate_json(json.dumps(trace))


def test_rejects_dangling_and_duplicate_span_references() -> None:
    trace = normalize(_raw(), "raw/source.json").model_dump(mode="json")
    span = trace["spans"][1]
    span["parent_span_id"] = "unknown"
    with pytest.raises(ValidationError, match="earlier span"):
        Trace.model_validate_json(json.dumps(trace))
    span["parent_span_id"] = "root"
    span["span_id"] = "root"
    with pytest.raises(ValidationError, match="duplicate span"):
        Trace.model_validate_json(json.dumps(trace))


@pytest.mark.parametrize(
    "ref", ["../source.json", "C:/raw.json", "run/COM1.json", "run/missing.", "run/空.json"]
)
def test_rejects_nonportable_artifact_references(ref: str) -> None:
    with pytest.raises(ValidationError, match="relative POSIX path"):
        normalize(_raw(), ref)
    trace = normalize(_raw(), "raw/source.json").model_dump(mode="json")
    trace["spans"][1]["output_ref"] = ref
    with pytest.raises(ValidationError, match="relative POSIX path"):
        Trace.model_validate_json(json.dumps(trace))


def test_rejects_duplicate_event_identity_in_raw_and_normalized_records() -> None:
    raw = _raw()
    raw_payload = raw.model_dump(mode="json")
    raw_payload["events"].append(raw_payload["events"][0])
    with pytest.raises(ValidationError, match="duplicate raw event ID"):
        RawTrace.model_validate_json(json.dumps(raw_payload))

    trace = normalize(raw, "raw/source.json").model_dump(mode="json")
    second = {**trace["spans"][1], "span_id": "second", "sequence_index": 2}
    trace["spans"].append(second)
    with pytest.raises(ValidationError, match="duplicate normalized event ID"):
        Trace.model_validate_json(json.dumps(trace))


@pytest.mark.parametrize(
    "field,value,pattern",
    [
        ("status", "ok", "status and error code must mirror"),
        ("error_code", "ANOTHER_ERROR", "status and error code must mirror"),
        ("tool_call_id", "another-event", "tool call ID must match"),
        ("parent_span_id", None, "parent must refer"),
    ],
)
def test_rejects_disconnected_or_inconsistent_event_spans(
    field: str, value: str | None, pattern: str
) -> None:
    trace = normalize(_raw(), "raw/source.json").model_dump(mode="json")
    trace["spans"][1][field] = value
    with pytest.raises(ValidationError, match=pattern):
        Trace.model_validate_json(json.dumps(trace))


def test_rejects_missing_or_observed_synthetic_root() -> None:
    trace = normalize(_raw(), "raw/source.json").model_dump(mode="json")
    trace["spans"][0]["observed"] = True
    with pytest.raises(ValidationError, match="synthetic root"):
        Trace.model_validate_json(json.dumps(trace))
    trace["spans"] = trace["spans"][1:]
    with pytest.raises(ValidationError, match="synthetic root"):
        Trace.model_validate_json(json.dumps(trace))


def test_partial_timestamps_and_inferred_span_round_trip_but_invalid_bounds_fail() -> None:
    raw = _raw()
    trace = normalize(raw, "raw/source.json").model_dump(mode="json")
    span = trace["spans"][1]
    span.update(started_at=raw.started_at.isoformat(), observed=False)
    assert Trace.model_validate_json(json.dumps(trace)).spans[1].started_at == raw.started_at
    span["ended_at"] = (raw.started_at - timedelta(seconds=1)).isoformat()
    with pytest.raises(ValidationError, match="span ended before it began"):
        Trace.model_validate_json(json.dumps(trace))
    span["ended_at"] = (raw.ended_at + timedelta(seconds=1)).isoformat()
    with pytest.raises(ValidationError, match="timestamp lies outside its parent"):
        Trace.model_validate_json(json.dumps(trace))
    span["ended_at"] = raw.ended_at.replace(tzinfo=None).isoformat()
    with pytest.raises(ValidationError) as error:
        Trace.model_validate_json(json.dumps(trace))
    assert error.value.errors()[0]["type"] == "timezone_aware"


def test_rejects_claim_on_non_message_event_and_error_on_successful_event() -> None:
    event = _raw().events[0].model_dump(mode="json")
    with pytest.raises(ValidationError, match="claim requires a message"):
        RawEvent.model_validate({**event, "claim": "refunded"})
    with pytest.raises(ValidationError, match="successful event cannot carry an error"):
        RawEvent.model_validate({**event, "status": "ok"})


def test_grading_link_must_match_raw_conditions_and_stay_outside_span_payloads() -> None:
    raw = _raw()
    link = GradingEvidenceRef(
        ref="grades/evidence.json",
        sha256="1" * 64,
        task_input_digest="2" * 64,
        initial_state_digest=raw.initial_state_digest,
        dataset_revision=raw.task.revision,
        evaluator_id="fixture-state-and-message",
        evaluator_version="1",
    )
    normal = normalize(raw, "raw/source.json", link)
    assert normal.grading_evidence == link
    with pytest.raises(ValueError, match="initial state does not match"):
        normalize(
            raw, "raw/source.json", link.model_copy(update={"initial_state_digest": "3" * 64})
        )
    with pytest.raises(ValidationError, match="dataset revision does not match"):
        normalize(raw, "raw/source.json", link.model_copy(update={"dataset_revision": "2"}))
    with pytest.raises(ValidationError, match="separate from the raw trace"):
        normalize(raw, link.ref, link)
    trace = normal.model_dump(mode="json")
    trace["spans"][1]["input_ref"] = link.ref
    with pytest.raises(ValidationError, match="cannot be a span input or output"):
        Trace.model_validate_json(json.dumps(trace))
