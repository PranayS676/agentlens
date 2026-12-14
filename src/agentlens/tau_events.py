"""Normalize observed Tau half-duplex text messages without model defaults."""

from datetime import UTC, datetime
from math import isfinite
from uuid import UUID, uuid5

from pydantic import JsonValue

from .trace_contracts import (
    Correlation,
    Diagnostic,
    DiagnosticCode,
    EventUsage,
    ExecutionDisposition,
    Participant,
    RecordedTime,
    Termination,
    TraceEvent,
)

_COMMON_FIELDS = {"role", "content", "turn_idx", "timestamp"}
_PARTICIPANT_FIELDS = _COMMON_FIELDS | {
    "tool_calls",
    "is_audio",
    "cost",
    "usage",
    "raw_data",
    "generation_time_seconds",
    "audio_format",
    "audio_content",
    "audio_path",
    "audio_script_gold",
    "speech_effects",
    "source_effects",
    "channel_effects",
    "turn_taking_action",
    "utterance_ids",
    "chunk_id",
    "is_final_chunk",
    "source",
    "contains_speech",
}
_AUDIO_FIELDS = {
    "audio_format",
    "audio_content",
    "audio_path",
    "audio_script_gold",
    "speech_effects",
    "source_effects",
    "channel_effects",
}
_REQUEST_FIELDS = {"id", "name", "arguments", "requestor"}
_RESULT_FIELDS = _COMMON_FIELDS | {"id", "requestor", "error", "execution_status"}


def recorded_time(value: JsonValue) -> RecordedTime | None:
    """Convert explicit UTC offsets and keep opaque wall-clock values unconverted."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return RecordedTime(raw=value, status="invalid")
    if parsed.utcoffset() is None or value.endswith(("-00:00", "-0000")):
        return RecordedTime(raw=value, status="naive")
    try:
        utc_time = parsed.astimezone(UTC)
    except (OverflowError, ValueError):
        return RecordedTime(raw=value, status="invalid")
    return RecordedTime(raw=value, utc=utc_time, status="offset")


def termination_category(native: str | None) -> Termination:
    if native in {"agent_stop", "user_stop"}:
        return "completed"
    if native == "max_steps":
        return "step_limit"
    if native == "timeout":
        return "timeout"
    if native in {
        "too_many_errors",
        "agent_error",
        "user_error",
        "infrastructure_error",
        "context_window_exceeded",
        "unexpected_error",
    }:
        return "execution_error"
    return "unknown"


def _participant(value: JsonValue) -> Participant | None:
    if value == "assistant":
        return "agent"
    if value == "user":
        return "user"
    return None


def _identifier(value: JsonValue) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _count(value: JsonValue) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _quantity(value: JsonValue) -> float | None:
    if type(value) in (int, float) and isinstance(value, int | float):
        try:
            if isfinite(value) and value >= 0:
                return float(value)
        except OverflowError:
            pass
    return None


class _EventNormalizer:
    def __init__(self, trace_id: UUID) -> None:
        self.trace_id = trace_id
        self.events: list[TraceEvent] = []
        self.warnings: list[Diagnostic] = []
        self.pending: dict[tuple[Participant, str], list[TraceEvent]] = {}

    def warn(self, code: DiagnosticCode, pointer: str) -> None:
        self.warnings.append(Diagnostic(code=code, source_pointer=pointer))

    def optional_fields(self, message: dict[str, JsonValue], pointer: str) -> None:
        time = message.get("timestamp")
        parsed = recorded_time(time)
        if time is not None and (parsed is None or parsed.status == "invalid"):
            self.warn("invalid_optional_field", f"{pointer}/timestamp")
        turn = message.get("turn_idx")
        if turn is not None and _count(turn) is None:
            self.warn("invalid_optional_field", f"{pointer}/turn_idx")

    def usage(self, message: dict[str, JsonValue], pointer: str) -> EventUsage | None:
        raw_usage = message.get("usage")
        cost = message.get("cost")
        duration = message.get("generation_time_seconds")
        if raw_usage is None and cost is None and duration is None:
            return None
        if raw_usage is not None and not isinstance(raw_usage, dict):
            self.warn("invalid_optional_field", f"{pointer}/usage")
        values = raw_usage if isinstance(raw_usage, dict) else {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if values.get(key) is not None and _count(values.get(key)) is None:
                self.warn("invalid_optional_field", f"{pointer}/usage/{key}")
        for key, value in (("cost", cost), ("generation_time_seconds", duration)):
            if value is not None and _quantity(value) is None:
                self.warn("invalid_optional_field", f"{pointer}/{key}")
        return EventUsage(
            input_tokens=_count(values.get("prompt_tokens")),
            output_tokens=_count(values.get("completion_tokens")),
            total_tokens=_count(values.get("total_tokens")),
            reported_cost_usd=_quantity(cost),
            generation_seconds=_quantity(duration),
        )

    def request(
        self,
        value: JsonValue,
        message: dict[str, JsonValue],
        pointer: str,
        index: int,
        role: Participant,
    ) -> None:
        if not isinstance(value, dict) or _identifier(value.get("name")) is None:
            raise ValueError(f"unsupported tool request structure at {pointer}")
        if value.get("arguments") is not None and not isinstance(value["arguments"], dict):
            raise ValueError(f"tool request arguments must be an object at {pointer}")
        if value.keys() - _REQUEST_FIELDS:
            self.warn("unrecognized_fields", pointer)
        native_id = _identifier(value.get("id"))
        if native_id is None:
            self.warn("missing_tool_id", pointer)

        requestor: Participant | None = role
        if value.get("requestor") is not None and _participant(value["requestor"]) != role:
            self.warn("tool_requestor_conflict", pointer)
            requestor = None
        event = TraceEvent(
            event_id=uuid5(self.trace_id, pointer),
            sequence=len(self.events),
            kind="tool_request",
            role=role,
            source_pointer=pointer,
            message_index=index,
            turn_index=_count(message.get("turn_idx")),
            timestamp=recorded_time(message.get("timestamp")),
            requestor=requestor,
            native_tool_id=native_id,
            tool_name=_identifier(value.get("name")),
        )
        self.events.append(event)
        if requestor is not None and native_id is not None:
            self.pending.setdefault((requestor, native_id), []).append(event)

    def result(self, value: JsonValue, pointer: str, index: int) -> None:
        if not isinstance(value, dict) or value.get("role") != "tool":
            raise ValueError(f"unsupported tool result structure at {pointer}")
        if value.keys() - _RESULT_FIELDS:
            self.warn("unrecognized_fields", pointer)
        self.optional_fields(value, pointer)
        content = value.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError(f"tool result content must be text at {pointer}")
        requestor = _participant(value.get("requestor"))
        native_id = _identifier(value.get("id"))
        if requestor is None:
            self.warn("missing_tool_requestor", pointer)
        if native_id is None:
            self.warn("missing_tool_id", pointer)

        link: UUID | None = None
        correlation: Correlation = "unresolved"
        if requestor is not None and native_id is not None:
            key = (requestor, native_id)
            candidates = self.pending.get(key, [])
            if len(candidates) == 1:
                link = self.pending.pop(key)[0].event_id
                correlation = "matched"
            elif candidates:
                # Without distinguishing evidence, consuming any occurrence
                # would claim a pairing that the archive never established.
                self.warn("ambiguous_tool_result", pointer)
                correlation = "ambiguous"
            else:
                self.warn("orphan_tool_result", pointer)
                correlation = "orphan"

        raw_status = value.get("execution_status")
        execution: ExecutionDisposition = "unknown"
        if raw_status == "executed":
            execution = "executed"
        elif raw_status == "rejected":
            execution = "blocked"
        elif raw_status is None:
            self.warn("missing_execution_status", pointer)
        else:
            self.warn("invalid_optional_field", f"{pointer}/execution_status")
        error = value.get("error")
        if error is not None and not isinstance(error, bool):
            self.warn("invalid_optional_field", f"{pointer}/error")
        if execution == "blocked" and error is False:
            raise ValueError(f"contradictory blocked tool result at {pointer}")
        self.events.append(
            TraceEvent(
                event_id=uuid5(self.trace_id, pointer),
                sequence=len(self.events),
                kind="tool_result",
                role="tool",
                source_pointer=pointer,
                message_index=index,
                turn_index=_count(value.get("turn_idx")),
                timestamp=recorded_time(value.get("timestamp")),
                has_text=isinstance(content, str) and bool(content),
                requestor=requestor,
                native_tool_id=native_id,
                request_event_id=link,
                correlation=correlation,
                execution=execution,
                tool_error=error if isinstance(error, bool) else None,
            )
        )

    def message(self, value: JsonValue, index: int) -> None:
        pointer = f"/messages/{index}"
        if not isinstance(value, dict):
            raise ValueError(f"message must be an object at {pointer}")
        if (value.get("is_audio") is not None and value["is_audio"] is not False) or any(
            value.get(key) is not None for key in _AUDIO_FIELDS
        ):
            raise ValueError(f"audio messages are unsupported at {pointer}")
        native_role = value.get("role")
        if native_role == "tool":
            if "tool_messages" in value:
                batch = value["tool_messages"]
                if (
                    not isinstance(batch, list)
                    or not batch
                    or value.keys() & {"id", "content", "requestor", "execution_status", "error"}
                ):
                    raise ValueError(f"unsupported multi-tool result structure at {pointer}")
                if value.keys() - {"role", "tool_messages"}:
                    self.warn("unrecognized_fields", pointer)
                for child, result in enumerate(batch):
                    self.result(result, f"{pointer}/tool_messages/{child}", index)
            else:
                self.result(value, pointer, index)
            return

        participant = _participant(native_role)
        if participant is None and native_role != "system":
            raise ValueError(f"unsupported message role at {pointer}")
        allowed = _PARTICIPANT_FIELDS if participant is not None else _COMMON_FIELDS
        if value.keys() - allowed:
            self.warn("unrecognized_fields", pointer)
        self.optional_fields(value, pointer)
        content = value.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError(f"participant message content must be text at {pointer}")
        calls = value.get("tool_calls")
        if calls is not None and (participant is None or not isinstance(calls, list)):
            raise ValueError(f"unsupported tool request list at {pointer}")
        self.events.append(
            TraceEvent(
                event_id=uuid5(self.trace_id, pointer),
                sequence=len(self.events),
                kind="message",
                role=participant if participant is not None else "system",
                source_pointer=pointer,
                message_index=index,
                turn_index=_count(value.get("turn_idx")),
                timestamp=recorded_time(value.get("timestamp")),
                usage=self.usage(value, pointer) if participant is not None else None,
                has_text=isinstance(content, str) and bool(content),
                has_tool_requests=bool(calls),
            )
        )
        if isinstance(calls, list) and participant is not None:
            for child, request in enumerate(calls):
                self.request(request, value, f"{pointer}/tool_calls/{child}", index, participant)


def normalize_events(
    messages: list[JsonValue], *, trace_id: UUID
) -> tuple[tuple[TraceEvent, ...], tuple[Diagnostic, ...]]:
    """Build an ordered trace from byte-decoded native fields, without Tau imports."""
    normalizer = _EventNormalizer(trace_id)
    for index, message in enumerate(messages):
        normalizer.message(message, index)
    for requests in normalizer.pending.values():
        for request in requests:
            normalizer.warn("unmatched_tool_request", request.source_pointer)
    return tuple(normalizer.events), tuple(normalizer.warnings)
