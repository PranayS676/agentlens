"""Versioned, benchmark-independent contracts for imported trace evidence."""

from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from .models import Count, Digest, Reference

Pointer = Annotated[str, Field(pattern=r"^(?:/(?:[^~/]|~[01])*)*$")]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Participant = Literal["agent", "user"]
Role = Literal["agent", "user", "system", "tool"]
EventKind = Literal["message", "tool_request", "tool_result"]
Termination = Literal["completed", "step_limit", "timeout", "execution_error", "unknown"]
ExecutionDisposition = Literal["executed", "blocked", "unknown"]
Correlation = Literal["matched", "orphan", "ambiguous", "unresolved"]
DiagnosticCode = Literal[
    "ambiguous_tool_result",
    "invalid_optional_field",
    "missing_execution_status",
    "missing_tool_id",
    "missing_tool_requestor",
    "orphan_tool_result",
    "tool_requestor_conflict",
    "unmatched_tool_request",
    "unrecognized_fields",
]


class TraceContract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class RecordedTime(TraceContract):
    raw: str
    utc: AwareDatetime | None = None
    status: Literal["offset", "naive", "invalid"]

    @model_validator(mode="after")
    def _validate_conversion(self) -> Self:
        if (self.status == "offset") != (self.utc is not None):
            raise ValueError("UTC time requires a known offset")
        return self


class EventUsage(TraceContract):
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    total_tokens: Count | None = None
    reported_cost_usd: Seconds | None = None
    generation_seconds: Seconds | None = None


class Diagnostic(TraceContract):
    code: DiagnosticCode
    source_pointer: Pointer


class TraceEvent(TraceContract):
    event_id: UUID
    sequence: Count
    kind: EventKind
    role: Role
    source_pointer: Pointer
    message_index: Count
    turn_index: Count | None = None
    timestamp: RecordedTime | None = None
    usage: EventUsage | None = None
    has_text: bool = False
    has_tool_requests: bool = False
    requestor: Participant | None = None
    native_tool_id: str | None = None
    tool_name: str | None = None
    request_event_id: UUID | None = None
    correlation: Correlation | None = None
    execution: ExecutionDisposition | None = None
    tool_error: bool | None = None

    @model_validator(mode="after")
    def _validate_event(self) -> Self:
        if (self.kind == "tool_result") != (self.role == "tool"):
            raise ValueError("only tool results have the tool role")
        if (self.correlation == "matched") != (self.request_event_id is not None):
            raise ValueError("only a matched result can reference a tool request")
        if self.kind == "tool_result":
            if self.correlation is None or self.execution is None:
                raise ValueError("tool results require correlation and execution status")
            if self.execution == "blocked" and self.tool_error is False:
                raise ValueError("a blocked tool result cannot explicitly report success")
        elif (
            self.correlation is not None
            or self.execution is not None
            or self.tool_error is not None
        ):
            raise ValueError("result statuses belong only to tool results")
        if self.kind == "tool_request":
            if self.role not in {"agent", "user"}:
                raise ValueError("a tool request must belong to a participant")
            if self.requestor is not None and self.requestor != self.role:
                raise ValueError("a tool requestor must agree with the participant role")
        if self.kind == "message" and any(
            value is not None for value in (self.requestor, self.native_tool_id, self.tool_name)
        ):
            raise ValueError("participant messages cannot carry tool identity fields")
        return self


class TraceRecord(TraceContract):
    schema_version: Literal["1.0"] = "1.0"
    record_type: Literal["agentlens.trace"] = "agentlens.trace"
    trace_id: UUID
    source_sha256: Digest
    source_ref: Reference
    source_pointer: Pointer = ""
    native_attempt_id: Annotated[str, Field(min_length=1)]
    task_id: Annotated[str, Field(min_length=1)]
    trial: Count | None = None
    seed: int | None = None
    native_termination: str | None
    termination: Termination
    started_at: RecordedTime | None = None
    ended_at: RecordedTime | None = None
    duration_seconds: Seconds | None = None
    capture_completeness: Literal["complete", "partial", "unknown"] = "unknown"
    events: tuple[TraceEvent, ...]
    warnings: tuple[Diagnostic, ...] = ()

    @model_validator(mode="after")
    def _validate_sequence(self) -> Self:
        seen: dict[UUID, TraceEvent] = {}
        consumed: set[UUID] = set()
        pointers: set[str] = set()
        for index, event in enumerate(self.events):
            if (
                event.sequence != index
                or event.event_id in seen
                or event.source_pointer in pointers
            ):
                raise ValueError("trace event identities and order must be unique and contiguous")
            if event.request_event_id is not None:
                request = seen.get(event.request_event_id)
                if (
                    request is None
                    or request.kind != "tool_request"
                    or request.requestor is None
                    or request.requestor != event.requestor
                    or request.native_tool_id is None
                    or request.native_tool_id != event.native_tool_id
                    or request.event_id in consumed
                ):
                    raise ValueError(
                        "tool result must match an earlier unused request for its role"
                    )
                consumed.add(request.event_id)
            seen[event.event_id] = event
            pointers.add(event.source_pointer)
        return self


class HarnessObservation(TraceContract):
    """Safe structural view of an offline observation."""

    event_id: UUID
    sequence: Count
    kind: EventKind
    role: Literal["agent", "user", "tool"]
    request_event_id: UUID | None = None
    execution: ExecutionDisposition | None = None
    tool_error: bool | None = None


def harness_projection(events: tuple[TraceEvent, ...]) -> tuple[HarnessObservation, ...]:
    """Project only structural metadata for events visible to the agent.

    Payloads, raw pointers, native IDs, timing, model usage, and system prompts
    are intentionally absent. Offline archives cannot authenticate message text
    or tell whether arbitrary tool payloads contain evaluator data.
    """
    visible: list[HarnessObservation] = []
    own_requests: set[UUID] = set()
    for event in events:
        if event.kind == "message" and event.role in {"agent", "user"}:
            if event.role == "user" and (event.has_tool_requests or not event.has_text):
                continue
        elif event.kind == "tool_request" and event.requestor == "agent" and event.role == "agent":
            own_requests.add(event.event_id)
        elif (
            event.kind == "tool_result"
            and event.role == "tool"
            and event.requestor == "agent"
            and event.correlation == "matched"
            and event.request_event_id in own_requests
        ):
            pass
        else:
            continue
        role = event.role
        if role == "system":
            continue
        visible.append(
            HarnessObservation(
                event_id=event.event_id,
                sequence=len(visible),
                kind=event.kind,
                role=role,
                request_event_id=event.request_event_id,
                execution=event.execution,
                tool_error=event.tool_error,
            )
        )
    return tuple(visible)
