"""Versioned contracts for offline fixture evidence."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

Slug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Count = Annotated[int, Field(ge=0)]
RunStatus = Literal[
    "completed", "execution_error", "timeout", "budget_exceeded", "cancelled", "invalid_trace"
]
Capture = Literal["complete", "partial", "unknown"]
EventStatus = Literal["ok", "error", "blocked"]
Claim = Literal["refunded", "ineligible", "unable"]


def _relative_reference(value: str) -> str:
    if any(part in {"", ".", ".."} for part in value.split("/")) or any(
        char in value for char in ("\\", ":", "\0")
    ):
        raise ValueError("expected a relative POSIX artifact reference")
    return value


Reference = Annotated[str, AfterValidator(_relative_reference)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    schema_version: Literal["1.0"] = "1.0"


class Variant(StrEnum):
    BASELINE = "baseline"
    RETRY = "retry"
    TARGETED = "targeted"
    CANDIDATE = "candidate"


class TaskRef(Record):
    benchmark: Slug = "fixture"
    revision: Slug = "1"
    domain: Slug = "retail"
    task_id: Slug
    task_family: Slug
    split: Literal["development"] = "development"
    public_input_ref: Reference

    @property
    def task_key(self) -> str:
        return f"{self.benchmark}@{self.revision}/{self.domain}/{self.task_id}"


class RawEvent(Record):
    event_id: Slug
    event_type: Literal["tool", "message", "guard"]
    name: Slug
    status: EventStatus
    order_id: Slug | None = None
    amount_cents: Count | None = None
    eligible: bool | None = None
    error_code: Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]*$")] | None = None
    claim: Claim | None = None
    permitted_amount_cents: Count | None = None
    state_revision: Count | None = None


class RawTrace(Record):
    task: TaskRef
    trace_id: UUID
    run_id: UUID
    variant: Variant
    events: tuple[RawEvent, ...]
    initial_state_digest: Digest
    parent_trace_id: UUID | None = None
    trial_index: Count = 0
    status: RunStatus = "completed"
    capture_completeness: Capture = "complete"
    started_at: AwareDatetime
    ended_at: AwareDatetime

    @model_validator(mode="after")
    def _validate_execution(self) -> Self:
        if self.parent_trace_id == self.trace_id:
            raise ValueError("a trace cannot be its own parent")
        if self.ended_at < self.started_at:
            raise ValueError("execution ended before it began")
        if len({event.event_id for event in self.events}) != len(self.events):
            raise ValueError("duplicate raw event ID")
        return self


class Usage(Record):
    tool_calls: Count | None = None
    model_requests: Count | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cost_usd: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None


class Span(Record):
    span_id: Slug
    parent_span_id: Slug | None = None
    sequence_index: Count
    event: RawEvent | None
    observed: bool = True
    component: Slug = "runner"
    agent_id: Slug = "support-agent"
    tool_call_id: Slug | None = None
    status: EventStatus = "ok"
    metrics: Usage = Field(default_factory=Usage)
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None
    input_ref: Reference | None = None
    output_ref: Reference | None = None
    error_code: str | None = None

    @property
    def event_type(self) -> str:
        return "agent" if self.event is None else self.event.event_type


class Trace(Record):
    trace_id: UUID
    run_id: UUID
    task_key: Annotated[str, Field(pattern=r"^[a-z0-9_-]+@[a-z0-9_-]+/[a-z0-9_-]+/[a-z0-9_-]+$")]
    trial_index: Count = 0
    agent_id: Slug = "support-agent"
    domain: Slug = "retail"
    parent_trace_id: UUID | None = None
    raw_artifact_ref: Reference
    normalization_version: Literal["fixture-v1"] = "fixture-v1"
    instrumentation_adapter_version: Literal["fixture-v1"] = "fixture-v1"
    capture_completeness: Capture = "complete"
    status: RunStatus = "completed"
    warnings: tuple[str, ...] = ()
    spans: tuple[Span, ...]

    @model_validator(mode="after")
    def _validate_graph(self) -> Self:
        if self.parent_trace_id == self.trace_id:
            raise ValueError("a trace cannot be its own parent")
        if self.task_key.split("/")[1] != self.domain:
            raise ValueError("task key and trace domain mismatch")
        seen: set[str] = set()
        for expected_sequence, span in enumerate(self.spans):
            if span.span_id in seen:
                raise ValueError("duplicate span ID")
            if span.sequence_index != expected_sequence:
                raise ValueError("span sequence must be contiguous and ordered")
            if span.parent_span_id is not None and span.parent_span_id not in seen:
                raise ValueError("span parent must refer to an earlier span")
            seen.add(span.span_id)
        return self


class Outcome(Record):
    trace_id: UUID
    task_success: bool | None
    native_score: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None
    rubric: dict[str, bool | None]
    state_verified: bool | None
    error: str | None = None
    evaluator_id: Literal["fixture-state-and-message"] = "fixture-state-and-message"
    evaluator_version: Literal["1"] = "1"


class RunManifest(Record):
    experiment_id: Digest
    run_id: UUID
    variant: Variant
    harness_id: Digest
    code_sha: str | None
    dirty_tree: bool | None
    source_digest: Digest
    dependency_lock_digest: Digest | None
    model_id: Literal["scripted-order-support"] = "scripted-order-support"
    simulator_id: Literal["order-support-fixture"] = "order-support-fixture"
    simulator_version: Literal["1"] = "1"
    dataset_revision: Literal["1"] = "1"
    split_digest: Digest
    evaluator_revision: Literal["fixture-state-and-message@1"] = "fixture-state-and-message@1"
    prompt_digest: Digest
    tool_digest: Digest
    policy_digest: Digest
    trials_per_task: Literal[1] = 1
    seed: int | None = None
    max_external_cost_usd: Literal[0] = 0
    started_at: AwareDatetime
    ended_at: AwareDatetime
    status: RunStatus
    trace_ids: tuple[UUID, ...]
    usage: Usage


def normalize(raw: RawTrace, raw_ref: str) -> Trace:
    """Preserve captured order and link each span to the original payload."""
    root = Span(
        span_id="root",
        sequence_index=0,
        event=None,
        observed=False,
        started_at=raw.started_at,
        ended_at=raw.ended_at,
    )
    components: dict[str, str] = {
        "tool": "tool_executor",
        "message": "response",
        "guard": "harness_guard",
    }
    spans = tuple(
        Span(
            span_id=f"event-{event.event_id}",
            parent_span_id=root.span_id,
            sequence_index=index,
            event=event,
            component=components[event.event_type],
            tool_call_id=event.event_id if event.event_type == "tool" else None,
            status=event.status,
            error_code=event.error_code,
            input_ref=raw_ref if event.order_id else None,
            output_ref=raw_ref,
        )
        for index, event in enumerate(raw.events, start=1)
    )
    return Trace(
        trace_id=raw.trace_id,
        run_id=raw.run_id,
        task_key=raw.task.task_key,
        trial_index=raw.trial_index,
        domain=raw.task.domain,
        parent_trace_id=raw.parent_trace_id,
        raw_artifact_ref=raw_ref,
        capture_completeness=raw.capture_completeness,
        status=raw.status,
        warnings=() if raw.capture_completeness == "complete" else ("incomplete capture",),
        spans=(root, *spans),
    )


def utc_now() -> datetime:
    from datetime import UTC

    return datetime.now(UTC)
