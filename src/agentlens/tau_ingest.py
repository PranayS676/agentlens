"""Offline import boundary for one pinned Tau text Results file."""

import json
from hashlib import sha256
from pathlib import Path
from typing import cast
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import JsonValue

from .artifacts import ArtifactStore, canonical_json, content_digest
from .models import Digest, Record, Reference
from .native_evaluation import NativeEvaluation, extract_native_evaluation
from .tau_events import normalize_events, recorded_time, termination_category
from .tau_provenance import (
    ImportDeclaration,
    ManifestTask,
    TaskManifest,
    validate_provenance,
    validate_simulation_provenance,
)
from .trace_contracts import HarnessObservation, TraceRecord, harness_projection

_IMPORTER = "agentlens-tau-text-v1"


class TraceIndexEntry(Record):
    trace_id: UUID
    trace_ref: Reference


class ImportIndex(Record):
    importer: str = _IMPORTER
    import_id: Digest
    source_sha256: Digest
    task_manifest_ref: Reference
    traces: tuple[TraceIndexEntry, ...]
    unknown_envelope_fields: int = 0


class HarnessAttempt(Record):
    trace_id: UUID
    observations: tuple[HarnessObservation, ...]


class HarnessIndex(Record):
    trace_ids: tuple[UUID, ...]


def _unique_json_members(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("source contains duplicate JSON member names")
        result[name] = value
    return result


def _invalid_number(_: str) -> None:
    raise ValueError("source contains a non-finite JSON number")


def _json_object(value: JsonValue, context: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object for {context}")
    return value


def _records(value: JsonValue, context: str) -> list[dict[str, JsonValue]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"expected a non-empty JSON array for {context}")
    return [_json_object(item, context) for item in value]


def _optional_int(value: JsonValue, field: str, *, signed: bool = False) -> int | None:
    if value is None:
        return None
    if type(value) is not int or (not signed and value < 0):
        raise ValueError(f"invalid recorded integer for {field}")
    return value


def _duration(value: JsonValue) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError("expected a non-negative number or null for duration")
    return float(value)


def _string(value: JsonValue, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected a non-empty string for {field}")
    return value


def _parse_results(payload: bytes) -> dict[str, JsonValue]:
    try:
        parsed = cast(
            JsonValue,
            json.loads(
                payload.decode("utf-8-sig"),
                object_pairs_hook=_unique_json_members,
                parse_constant=_invalid_number,
            ),
        )
        # Reject overflowing exponent syntax and unpaired surrogates before publishing.
        canonical_json(parsed)
    except (UnicodeError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("source is not a supported UTF-8 Results JSON document") from exc
    result = _json_object(parsed, "Results")
    if result.get("simulation_index") is not None:
        raise ValueError("directory Results bundles are unsupported")
    return result


def _prepare_attempt(
    simulation: dict[str, JsonValue],
    position: int,
    task: dict[str, JsonValue],
    metadata: ManifestTask,
    manifest: TaskManifest,
    info: dict[str, JsonValue],
    source_sha256: str,
    raw_ref: str,
) -> tuple[TraceRecord, NativeEvaluation]:
    if simulation.get("mode") != "half_duplex" or simulation.get("ticks") is not None:
        raise ValueError("only recorded half-duplex text simulations are supported")
    if simulation.get("speech_environment") is not None or simulation.get("agent_voice"):
        raise ValueError("voice results are unsupported")
    validate_simulation_provenance(simulation, task, manifest)
    native_id = _string(simulation.get("id"), "simulation ID")
    task_id = metadata.task_id
    trace_id = uuid5(
        NAMESPACE_URL, f"agentlens:tau-attempt:{manifest.upstream_commit}:en:retail:{native_id}"
    )
    native_termination = _string(simulation.get("termination_reason"), "termination reason")
    status = termination_category(native_termination)
    raw_messages = simulation.get("messages")
    if raw_messages is not None and not isinstance(raw_messages, list):
        raise ValueError("simulation messages must be an array or null")
    if raw_messages is None and status == "completed":
        raise ValueError("completed text simulation lacks its message array")
    events, warnings = normalize_events(raw_messages or [], trace_id=trace_id)
    trace = TraceRecord(
        trace_id=trace_id,
        source_sha256=source_sha256,
        source_ref=raw_ref,
        source_pointer=f"/simulations/{position}",
        native_attempt_id=native_id,
        task_id=task_id,
        trial=_optional_int(simulation.get("trial"), "trial"),
        seed=_optional_int(simulation.get("seed"), "seed", signed=True),
        native_termination=native_termination,
        termination=status,
        started_at=recorded_time(simulation.get("start_time")),
        duration_seconds=_duration(simulation.get("duration")),
        ended_at=recorded_time(simulation.get("end_time")),
        capture_completeness=(
            "unknown" if raw_messages is not None and status == "completed" else "partial"
        ),
        events=events,
        warnings=warnings,
    )
    grade = extract_native_evaluation(
        simulation.get("reward_info"),
        task,
        info,
        trace_id=trace_id,
        termination=native_termination,
        source_ref=raw_ref,
        source_pointer=(
            f"/simulations/{position}/reward_info"
            if "reward_info" in simulation
            else f"/simulations/{position}"
        ),
    )
    return trace, grade


def _ensure_consistent_attempt(store: ArtifactStore, ref: str, anchor: dict[str, str]) -> None:
    try:
        before = store.read_bytes(ref)
    except FileNotFoundError:
        return
    if before != canonical_json(anchor):
        raise ValueError("a previously imported native attempt identity has different content")


def ingest_tau_text(source: Path, output: Path, declaration: ImportDeclaration) -> ImportIndex:
    """Validate and publish one import. A receipt is written only after its records."""
    payload = source.read_bytes()
    digest = sha256(payload).hexdigest()
    raw_ref = f"protected/raw/{digest}.json"
    envelope = _parse_results(payload)
    info = _json_object(envelope.get("info"), "Results info")
    tasks = _records(envelope.get("tasks"), "Results tasks")
    simulations = _records(envelope.get("simulations"), "Results simulations")
    manifest = validate_provenance(info, tasks, declaration, digest)
    tasks_by_id = {_string(task.get("id"), "task ID"): task for task in tasks}
    metadata_by_id = {task.task_id: task for task in manifest.tasks}
    attempts: list[tuple[TraceRecord, NativeEvaluation, dict[str, str]]] = []
    seen: set[UUID] = set()
    info_digest = content_digest(info)
    for position, simulation in enumerate(simulations):
        task_id = _string(simulation.get("task_id"), "simulation task ID")
        metadata = metadata_by_id.get(task_id)
        if metadata is None:
            raise ValueError("simulation task is outside the authorized development scope")
        trace, grade = _prepare_attempt(
            simulation, position, tasks_by_id[task_id], metadata, manifest, info, digest, raw_ref
        )
        if trace.trace_id in seen:
            raise ValueError("duplicate native attempt identity in Results")
        seen.add(trace.trace_id)
        anchor = {
            "simulation_digest": content_digest(simulation),
            "task_input_digest": metadata.task_input_digest,
            "native_task_digest": content_digest(tasks_by_id[task_id]),
            "native_info_digest": info_digest,
            "source_kind": declaration.source_kind,
        }
        attempts.append((trace, grade, anchor))

    import_id = content_digest(
        {
            "importer": _IMPORTER,
            "sha256": digest,
            "declaration": {
                **declaration.model_dump(mode="json"),
                "task_ids": sorted(declaration.task_ids),
            },
        }
    )
    analysis_root = f"analysis/imports/{import_id}"
    harness_root = f"harness/imports/{import_id}"
    protected_root = f"protected/imports/{import_id}"
    store = ArtifactStore(output)

    for trace, _, anchor in attempts:
        _ensure_consistent_attempt(store, f"protected/attempts/{trace.trace_id}.json", anchor)
    for trace, _, anchor in attempts:
        store.write_json(f"protected/attempts/{trace.trace_id}.json", anchor)

    store.write_bytes(raw_ref, payload)
    manifest_ref = f"{analysis_root}/tasks.json"
    store.write_json(manifest_ref, manifest)
    traces = []
    observations = []
    for trace, grade, _ in attempts:
        trace_ref = f"{analysis_root}/traces/{trace.trace_id}.json"
        store.write_json(trace_ref, trace)
        store.write_json(f"{protected_root}/grades/{trace.trace_id}.json", grade)
        filename = f"{trace.trace_id}.json"
        store.write_json(
            f"{harness_root}/{filename}",
            HarnessAttempt(trace_id=trace.trace_id, observations=harness_projection(trace.events)),
        )
        traces.append(TraceIndexEntry(trace_id=trace.trace_id, trace_ref=trace_ref))
        observations.append(trace.trace_id)
    store.write_json(f"{harness_root}/index.json", HarnessIndex(trace_ids=tuple(observations)))
    index = ImportIndex(
        import_id=import_id,
        source_sha256=digest,
        task_manifest_ref=manifest_ref,
        traces=tuple(traces),
        unknown_envelope_fields=len(
            envelope.keys() - {"info", "tasks", "simulations", "timestamp", "simulation_index"}
        ),
    )
    store.write_json(f"{analysis_root}/index.json", index)
    return index
