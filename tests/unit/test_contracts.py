import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agentlens.models import RawEvent, RawTrace, TaskRef, Trace, Variant, normalize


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


def test_rejects_unsafe_raw_reference() -> None:
    with pytest.raises(ValidationError, match="relative POSIX"):
        normalize(_raw(), "../source.json")
