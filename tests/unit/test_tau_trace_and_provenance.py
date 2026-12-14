"""Adversarial tests for role correlation, pin checks, and redaction."""

from copy import deepcopy
from hashlib import sha256
from json import dumps
from uuid import uuid4

import pytest
from pydantic import JsonValue, ValidationError

from agentlens.tau_events import normalize_events, recorded_time, termination_category
from agentlens.tau_provenance import (
    TAU_BINDING,
    TAU_COMMIT,
    TAU_DATASET,
    TAU_FRAME,
    ImportDeclaration,
    validate_provenance,
    validate_simulation_provenance,
)
from agentlens.trace_contracts import TraceRecord, harness_projection


def _request(native_id: str | None, owner: str | None = None) -> dict[str, JsonValue]:
    call: dict[str, JsonValue] = {"id": native_id, "name": "fictional_tool", "arguments": {}}
    if owner is not None:
        call["requestor"] = owner
    return call


def _result(
    native_id: str | None,
    owner: str | None = "assistant",
    *,
    disposition: str | None = "executed",
    error: bool | None = False,
) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {"role": "tool", "id": native_id}
    if owner is not None:
        result["requestor"] = owner
    if disposition is not None:
        result["execution_status"] = disposition
    if error is not None:
        result["error"] = error
    return result


def test_grouped_calls_resolve_by_role_and_sequential_reuse() -> None:
    source: list[JsonValue] = [
        {"role": "assistant", "tool_calls": [_request("shared"), _request("other")]},
        {"role": "user", "tool_calls": [_request("shared", "user")]},
        {
            "role": "tool",
            "tool_messages": [
                _result("shared", "user"),
                _result("other", error=True),
                _result("shared"),
            ],
        },
        {"role": "assistant", "tool_calls": [_request("shared")]},
        _result("shared", disposition="rejected", error=True),
    ]
    trace_id = uuid4()
    events, warnings = normalize_events(source, trace_id=trace_id)
    assert not warnings
    assert normalize_events(source, trace_id=trace_id)[0] == events
    assert len({event.event_id for event in events}) == len(events)
    requests = [event for event in events if event.kind == "tool_request"]
    results = [event for event in events if event.kind == "tool_result"]
    assert [result.request_event_id for result in results] == [
        requests[2].event_id,
        requests[1].event_id,
        requests[0].event_id,
        requests[3].event_id,
    ]
    assert [event.execution for event in results] == ["executed", "executed", "executed", "blocked"]
    assert [event.tool_error for event in results] == [False, True, False, True]
    assert results[1].source_pointer == "/messages/2/tool_messages/1"
    projection = harness_projection(events)
    assert results[0].event_id not in {event.event_id for event in projection}
    assert [event.sequence for event in projection] == list(range(len(projection)))


def test_ambiguity_and_absence_are_conservative() -> None:
    source: list[JsonValue] = [
        _result("late"),
        {"role": "assistant", "tool_calls": [_request("same"), _request("same"), _request(None)]},
        _result("same", disposition=None, error=None),
        _result(None, owner=None),
        _result("never"),
        {"role": "assistant", "tool_calls": [_request("conflict", "user")]},
        _result("conflict"),
    ]
    events, warnings = normalize_events(source, trace_id=uuid4())
    results = [event for event in events if event.kind == "tool_result"]
    assert [event.correlation for event in results] == [
        "orphan",
        "ambiguous",
        "unresolved",
        "orphan",
        "orphan",
    ]
    assert all(event.request_event_id is None for event in results)
    assert results[1].execution == "unknown"
    assert results[1].tool_error is None
    assert {
        "ambiguous_tool_result",
        "missing_tool_id",
        "missing_tool_requestor",
        "missing_execution_status",
        "orphan_tool_result",
        "tool_requestor_conflict",
    } <= {warning.code for warning in warnings}


def test_missing_timing_and_usage_stay_unknown() -> None:
    messages: list[JsonValue] = [
        {"role": "user", "content": "hello", "timestamp": "2026-01-01T09:00:00"},
        {
            "role": "assistant",
            "content": "",
            "timestamp": "2026-01-01T09:01:00-05:00",
            "usage": {"prompt_tokens": 32},
        },
        {"role": "assistant", "content": None},
    ]
    trace_id = uuid4()
    events, warnings = normalize_events(messages, trace_id=trace_id)
    assert not warnings
    assert events[0].timestamp is not None and events[0].timestamp.utc is None
    assert events[0].usage is None
    offset = events[1].timestamp
    assert offset is not None and offset.utc is not None and offset.utc.hour == 14
    usage = events[1].usage
    assert usage is not None and usage.input_tokens == 32 and usage.output_tokens is None
    assert events[2].timestamp is None
    unknown_offset = recorded_time("2026-01-01T00:00:00-00:00")
    assert unknown_offset is not None and unknown_offset.utc is None
    assert termination_category("user_error") == "execution_error"
    assert termination_category("new-status") == "unknown"


@pytest.mark.parametrize(
    "message",
    [
        {"role": "assistant", "content": "speech", "is_audio": True},
        {"role": "assistant", "content": {}, "is_audio": False},
        {"role": "tool", "tool_messages": [{"role": "assistant"}]},
        _result("one", disposition="rejected", error=False),
    ],
)
def test_invalid_text_message_shapes_are_rejected(message: JsonValue) -> None:
    with pytest.raises(ValueError):
        normalize_events([message], trace_id=uuid4())


def test_trace_contract_rejects_a_forward_correlation() -> None:
    trace_id = uuid4()
    events, _ = normalize_events(
        [{"role": "assistant", "tool_calls": [_request("one")]}, _result("one")],
        trace_id=trace_id,
    )
    bad = (events[2].model_copy(update={"sequence": 0}),)
    with pytest.raises(ValidationError, match="earlier unused request"):
        TraceRecord(
            trace_id=trace_id,
            source_ref="protected/raw/a.json",
            source_sha256="a" * 64,
            task_id="fictional-task",
            native_attempt_id="opaque",
            native_termination="user_stop",
            termination="completed",
            events=bad,
        )


def _provenance() -> tuple[dict[str, JsonValue], list[dict[str, JsonValue]]]:
    conditions: dict[str, JsonValue] = {"max_errors": 2, "llm_user": "offline-example"}
    return {
        "git_commit": TAU_COMMIT,
        "language": "en",
        "environment_info": {"domain_name": "retail"},
        "max_errors": 2,
        "user_info": {"llm": "offline-example"},
        "benchmark": {
            "benchmark_version": TAU_FRAME,
            "frame_revision": TAU_DATASET,
            "binding_revision": TAU_BINDING,
            "language": "en",
            "domain": "retail",
            "canonical_task_ids": ["fictional-task", "fictional-unused"],
            "selected_task_ids": ["fictional-task"],
            "trials": [0],
            "conditions": conditions,
            "condition_fingerprint": sha256(
                dumps(conditions, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        },
    }, [
        {
            "id": "fictional-task",
            "user_scenario": {"instructions": "fictional simulator only"},
            "evaluation_criteria": {"actions": [{"name": "fictional reference action"}]},
        }
    ]


def _declaration() -> ImportDeclaration:
    return ImportDeclaration(source_kind="synthetic", task_ids=("fictional-task",))


def test_manifest_reports_operator_scope_and_keeps_hidden_inputs_out() -> None:
    info, tasks = _provenance()
    original = validate_provenance(info, tasks, _declaration(), "a" * 64)
    row = original.tasks[0]
    assert row.task_family is None and row.scope == "development"
    assert original.provenance.producer_authenticated is False
    assert original.provenance.frozen_population_verified is False
    assert "fictional simulator only" not in original.model_dump_json()
    assert "fictional reference action" not in original.model_dump_json()

    amended = deepcopy(tasks)
    amended[0]["evaluation_criteria"] = {"actions": []}
    same_input = validate_provenance(info, amended, _declaration(), "b" * 64)
    assert same_input.tasks[0].task_input_digest == row.task_input_digest
    amended[0]["user_scenario"] = {"instructions": "another prompt"}
    different_input = validate_provenance(info, amended, _declaration(), "c" * 64)
    assert different_input.tasks[0].task_input_digest != row.task_input_digest


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("frame_revision", "different-revision"),
        ("binding_revision", "0" * 64),
        ("language", "es"),
        ("conditions", {"max_errors": 4}),
        ("trials", [1]),
        ("selected_task_ids", ["fictional-unused"]),
    ],
)
def test_provenance_rejects_mismatched_or_unapproved_metadata(field: str, value: JsonValue) -> None:
    info, tasks = _provenance()
    benchmark = info["benchmark"]
    assert isinstance(benchmark, dict)
    benchmark[field] = value
    with pytest.raises(ValueError):
        validate_provenance(info, tasks, _declaration(), "a" * 64)


def test_provenance_rejects_contradictions_and_excess_scope_even_with_valid_fingerprint() -> None:
    info, tasks = _provenance()
    info["user_info"] = {"llm": "different-model"}
    with pytest.raises(ValueError, match="participant settings conflict"):
        validate_provenance(info, tasks, _declaration(), "a" * 64)
    info, tasks = _provenance()
    info["max_errors"] = 4
    with pytest.raises(ValueError, match="settings conflict"):
        validate_provenance(info, tasks, _declaration(), "a" * 64)
    info, tasks = _provenance()
    tasks.append({"id": "fictional-unused", "user_scenario": {}})
    with pytest.raises(ValueError, match="inventory"):
        validate_provenance(info, tasks, _declaration(), "a" * 64)


def test_attempt_context_and_trial_are_cross_checked() -> None:
    info, tasks = _provenance()
    manifest = validate_provenance(info, tasks, _declaration(), "a" * 64)
    sim: dict[str, JsonValue] = {"task_id": "fictional-task", "trial": None}
    validate_simulation_provenance(sim, tasks[0], manifest)
    sim["trial"] = 1
    with pytest.raises(ValueError, match="trial"):
        validate_simulation_provenance(sim, tasks[0], manifest)
    sim["trial"] = 0
    sim["language_context"] = {
        "language": "en",
        "mode": "text",
        "canonical_task_id": "fictional-task",
        "task_sha256": "0" * 64,
    }
    with pytest.raises(ValueError, match="task digest"):
        validate_simulation_provenance(sim, tasks[0], manifest)
