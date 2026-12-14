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

from agentlens.artifacts import validate_reference

Slug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Count = Annotated[int, Field(ge=0)]
RunStatus = Literal[
    "completed", "execution_error", "timeout", "budget_exceeded", "cancelled", "invalid_trace"
]
Capture = Literal["complete", "partial", "unknown"]
EventStatus = Literal["ok", "error", "blocked"]
Claim = Literal["refunded", "ineligible", "unable"]


Reference = Annotated[str, AfterValidator(validate_reference)]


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


class GradingEvidenceRef(Record):
    ref: Reference
    sha256: Digest
    task_input_digest: Digest
    initial_state_digest: Digest
    dataset_revision: Slug
    evaluator_id: Slug
    evaluator_version: Slug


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

    @model_validator(mode="after")
    def _validate_payload(self) -> Self:
        if self.claim is not None and self.event_type != "message":
            raise ValueError("a completion claim requires a message event")
        if self.status == "ok" and self.error_code is not None:
            raise ValueError("a successful event cannot carry an error code")
        if self.event_type == "guard" and self.status != "blocked":
            raise ValueError("a guard event must describe a blocked action")
        return self


class RawTrace(Record):
    task: TaskRef
    trace_id: UUID
    run_id: UUID
    variant: Variant
    events: tuple[RawEvent, ...]
    initial_state_digest: Digest
    final_state_digest: Digest | None = None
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

    @model_validator(mode="after")
    def _validate_event(self) -> Self:
        if (
            self.started_at is not None
            and self.ended_at is not None
            and self.ended_at < self.started_at
        ):
            raise ValueError("span ended before it began")
        if self.event is None:
            if self.observed or self.parent_span_id is not None or self.tool_call_id is not None:
                raise ValueError("an eventless span must be a synthetic root")
            return self
        if self.status != self.event.status or self.error_code != self.event.error_code:
            raise ValueError("span status and error code must mirror the event")
        expected_call_id = self.event.event_id if self.event.event_type == "tool" else None
        if self.tool_call_id != expected_call_id:
            raise ValueError("span tool call ID must match the event identity for a tool event")
        return self

    @property
    def event_type(self) -> str:
        return "agent" if self.event is None else self.event.event_type


class Trace(Record):
    trace_id: UUID
    run_id: UUID
    variant: Variant | None = None
    task_key: Annotated[str, Field(pattern=r"^[a-z0-9_-]+@[a-z0-9_-]+/[a-z0-9_-]+/[a-z0-9_-]+$")]
    trial_index: Count = 0
    agent_id: Slug = "support-agent"
    domain: Slug = "retail"
    parent_trace_id: UUID | None = None
    raw_artifact_ref: Reference
    grading_evidence: GradingEvidenceRef | None = None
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
        if self.grading_evidence is not None:
            task_revision = self.task_key.split("/")[0].split("@")[1]
            if self.grading_evidence.dataset_revision != task_revision:
                raise ValueError("grading evidence dataset revision does not match the trace")
            if self.grading_evidence.ref == self.raw_artifact_ref:
                raise ValueError("grading evidence must be separate from the raw trace")
        if not self.spans or self.spans[0].event is not None:
            raise ValueError("a trace must begin with a synthetic root span")
        bounds: dict[str, tuple[datetime | None, datetime | None]] = {}
        seen_events: set[str] = set()
        for expected_sequence, span in enumerate(self.spans):
            if span.span_id in bounds:
                raise ValueError("duplicate span ID")
            if span.sequence_index != expected_sequence:
                raise ValueError("span sequence must be contiguous and ordered")
            inherited_start, inherited_end = None, None
            if expected_sequence:
                if span.parent_span_id is None or span.parent_span_id not in bounds:
                    raise ValueError("span parent must refer to an earlier span")
                inherited_start, inherited_end = bounds[span.parent_span_id]
                for timestamp in (span.started_at, span.ended_at):
                    if timestamp is None:
                        continue
                    if (inherited_start is not None and timestamp < inherited_start) or (
                        inherited_end is not None and timestamp > inherited_end
                    ):
                        raise ValueError("span timestamp lies outside its parent")
            if span.event is not None:
                if span.event.event_id in seen_events:
                    raise ValueError("duplicate normalized event ID")
                seen_events.add(span.event.event_id)
            if self.grading_evidence is not None and self.grading_evidence.ref in (
                span.input_ref,
                span.output_ref,
            ):
                raise ValueError("grading evidence cannot be a span input or output")
            bounds[span.span_id] = (
                span.started_at or inherited_start,
                span.ended_at or inherited_end,
            )
        return self


class Outcome(Record):
    trace_id: UUID
    task_success: bool | None
    native_score: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None
    rubric: dict[str, bool | None]
    state_verified: bool | None
    error: str | None = None
    evaluator_id: Slug = "fixture-state-and-message"
    evaluator_version: Slug = "1"
    grading_evidence: GradingEvidenceRef | None = None

    @model_validator(mode="after")
    def _validate_grading_identity(self) -> Self:
        link = self.grading_evidence
        if link is not None and (
            link.evaluator_id != self.evaluator_id
            or link.evaluator_version != self.evaluator_version
        ):
            raise ValueError("grading evidence evaluator identity does not match the outcome")
        return self


class RunManifest(Record):
    experiment_id: Digest
    run_id: UUID
    variant: Variant
    harness_id: Digest
    harness_config: Slug
    code_sha: str | None
    dirty_tree: bool | None
    source_digest: Digest
    dependency_lock_digest: Digest | None
    model_id: Literal["scripted-order-support"] = "scripted-order-support"
    simulator_id: Literal["order-support-fixture"] = "order-support-fixture"
    simulator_version: Literal["1"] = "1"
    dataset_revision: Slug = "1"
    split_digest: Digest
    evaluator_revision: Annotated[
        str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*@[a-z0-9][a-z0-9_-]*$")
    ] = "fixture-state-and-message@1"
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


def normalize(
    raw: RawTrace, raw_ref: str, grading_evidence: GradingEvidenceRef | None = None
) -> Trace:
    """Preserve captured order and link each span to the original payload."""
    if (
        grading_evidence is not None
        and grading_evidence.initial_state_digest != raw.initial_state_digest
    ):
        raise ValueError("grading evidence initial state does not match the raw trace")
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
        variant=raw.variant,
        task_key=raw.task.task_key,
        trial_index=raw.trial_index,
        domain=raw.task.domain,
        parent_trace_id=raw.parent_trace_id,
        raw_artifact_ref=raw_ref,
        grading_evidence=grading_evidence,
        capture_completeness=raw.capture_completeness,
        status=raw.status,
        warnings=() if raw.capture_completeness == "complete" else ("incomplete capture",),
        spans=(root, *spans),
    )


def utc_now() -> datetime:
    from datetime import UTC

    return datetime.now(UTC)
