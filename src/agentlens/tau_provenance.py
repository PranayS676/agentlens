"""Validate offline Tau export declarations and project a development task manifest."""

from copy import deepcopy
from hashlib import sha256
from json import dumps
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from agentlens.models import Digest, Record

TAU_COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"
TAU_FRAME = "text-v1"
TAU_DATASET = "regional-release-data-v16"
TAU_BINDING = "e73f190f6820db05b0baa8472505f4676d3c40114bae0fe93f5fbd56d8321bf3"

# SHA-256 of the compact JSON task_ids array in the pinned retail_50 subset.
# This validates the native inventory without shipping the dataset or task IDs.
_RETAIL_POPULATION_SHA256 = "0d164511d52bd6457bb040617f66c6822cd539f375bfec2ffdec2a358dd90cda"

_RETAIL_ARTIFACTS: dict[str, JsonValue] = {
    "pack_sha256": "6453ef2c2f06ca34fb0a4f90841780913a2f7af28b680a08be402190876e6435",
    "tasks_sha256": "2ba1277c495189385f000e1c001a7f775c40c2a768a7146c730ab769b1157690",
    "metadata_sha256": "2c28ba93593c772a1708c2fa25a654f3a301e1e432914a4fca16377e17150524",
    "scenario_mode": "pack",
    "scenario_sha256": "0f173e03eaa245fa9ce9c5b6c177be03910f49f2d93ad661c66a84293d7bb9b0",
    "localization_map_sha256": None,
    "localization_revision": None,
    "runtime_rules_version": "regional-tools-v1",
    "runtime_rules_sha256": "03443b64d7dcaadcfe33458ef532c6f757265137e559fb68f47c4b21ef817b6a",
}

# Runtime inputs, deliberately excluding the evaluator's reference actions, criteria
# and commentary. The input projection is hashed and never exported as data.
_TASK_INPUT_FIELDS = ("user_scenario", "initial_state", "user_tools", "agent_opener")
SourceKind = Literal["native_export", "synthetic"]
TaskId = Annotated[str, Field(min_length=1, max_length=255, pattern=r"\S")]
Digest40 = Annotated[str, Field(pattern=r"^[a-f0-9]{40}$")]


class ImportDeclaration(Record):
    """Operator-supplied scope and optional expected digest, not an attestation."""

    source_kind: SourceKind
    task_ids: tuple[TaskId, ...]
    expected_source_sha256: Digest | None = None
    upstream_commit: Digest40 = TAU_COMMIT
    benchmark_revision: str = TAU_FRAME
    dataset_revision: str = TAU_DATASET
    locale_binding_sha256: Digest = TAU_BINDING
    locale: str = "en"
    domain: str = "retail"
    mode: str = "text"

    @model_validator(mode="after")
    def _validate_allowlist(self) -> Self:
        if not self.task_ids or len(self.task_ids) != len(set(self.task_ids)):
            raise ValueError("development allowlist must contain unique task IDs")
        return self


class SourceProvenance(Record):
    """Separate byte checks and pin comparisons from claims about the producer."""

    source_kind: SourceKind
    source_sha256: Digest
    expected_source_sha256: Digest | None
    benchmark_conditions_sha256: Digest
    canonical_population_sha256: Digest
    frozen_population_verified: bool
    locale_artifact_digests_matched: bool | None
    recorded_pins_matched: Literal[True] = True
    producer_authenticated: Literal[False] = False
    development_scope_declared_by_operator: Literal[True] = True


class ManifestTask(Record):
    task_id: TaskId
    task_input_digest: Digest
    task_family: str | None = None
    scope: Literal["development"] = "development"


class TaskManifest(Record):
    """Benchmark-independent identities and provenance without evaluator inputs."""

    record_type: Literal["task_manifest"] = "task_manifest"
    benchmark: str
    benchmark_revision: str
    upstream_commit: Digest40
    dataset_revision: str
    domain: str
    locale: str
    locale_binding_sha256: Digest
    mode: Literal["text"] = "text"
    authorized_task_ids: tuple[TaskId, ...]
    trials: tuple[int, ...]
    tasks: tuple[ManifestTask, ...]
    provenance: SourceProvenance


def _native_digest(value: JsonValue) -> str:
    """Match Tau fingerprints: compact, sorted JSON with escaped non-ASCII."""
    return sha256(
        dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _require_object(value: JsonValue, label: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _require_ids(value: JsonValue, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a nonempty ID array")
    ids = []
    for identifier in value:
        if not isinstance(identifier, str) or not identifier.strip() or len(identifier) > 255:
            raise ValueError(f"{label} contains an invalid task ID")
        ids.append(identifier)
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label} contains duplicate task IDs")
    return tuple(ids)


def _strip_history_timestamps(payload: dict[str, JsonValue]) -> None:
    initial_state = payload.get("initial_state")
    if not isinstance(initial_state, dict):
        return
    history = initial_state.get("message_history")
    if isinstance(history, list):
        for message in history:
            if isinstance(message, dict):
                # Tau strips load-time history timestamps before computing task_sha256.
                message.pop("timestamp", None)


def _task_input_digest(task: dict[str, JsonValue]) -> str:
    if not isinstance(task.get("user_scenario"), dict):
        raise ValueError("task is missing a user scenario object")
    if task.get("initial_state") is not None:
        _require_object(task["initial_state"], "task initial state")
    payload = {field: deepcopy(task.get(field)) for field in _TASK_INPUT_FIELDS}
    _strip_history_timestamps(payload)
    return _native_digest(payload)


def _validate_context(value: JsonValue, task: dict[str, JsonValue], *, native: bool) -> None:
    context = _require_object(value, "task language context")
    if (
        context.get("language") != "en"
        or context.get("mode") != "text"
        or context.get("canonical_task_id") != task.get("id")
        or context.get("pack_extension") is not None
        or context.get("cross_lingual") not in (None, False)
    ):
        raise ValueError("task language context conflicts with the pinned English text cell")
    if native and any(context.get(key) != value for key, value in _RETAIL_ARTIFACTS.items()):
        raise ValueError("task language context conflicts with the pinned locale artifacts")
    binding_fields = (
        "pack_revision",
        "domain_revision",
        "prompt_version",
        "guideline_template_version",
        "assignment_version",
    )
    if native and all(field in context for field in binding_fields):
        binding: dict[str, JsonValue] = {
            "mode": "text",
            **_RETAIL_ARTIFACTS,
            **{field: context[field] for field in binding_fields},
        }
        if _native_digest(binding) != TAU_BINDING:
            raise ValueError("runtime language context does not reproduce the pinned binding")
    declared_task_sha = context.get("task_sha256")
    if declared_task_sha is not None:
        projected = deepcopy(task)
        _strip_history_timestamps(projected)
        if declared_task_sha != _native_digest(projected):
            raise ValueError("recorded task digest does not match the embedded task")


def _check_condition_copies(conditions: dict[str, JsonValue], info: dict[str, JsonValue]) -> None:
    # These keys are recorded in both shapes by the pinned text runner.
    for key in (
        "communicate_scoring",
        "domain_tools_version",
        "max_errors",
        "num_trials",
        "retrieval_config",
        "retrieval_config_kwargs",
        "seed",
    ):
        if key in conditions and key in info and conditions[key] != info[key]:
            raise ValueError("recorded settings conflict with benchmark conditions")
    if conditions.get("max_steps") is not None and "max_steps" in info:
        if conditions["max_steps"] != info["max_steps"]:
            raise ValueError("recorded maximum steps conflict with benchmark conditions")

    for role in ("agent", "user"):
        recorded = info.get(f"{role}_info")
        if isinstance(recorded, dict):
            for native_key, condition_key in (
                ("implementation", role),
                ("llm", f"llm_{role}"),
                ("llm_args", f"llm_args_{role}"),
            ):
                if (
                    native_key in recorded
                    and condition_key in conditions
                    and recorded[native_key] != conditions[condition_key]
                ):
                    raise ValueError(
                        "recorded participant settings conflict with benchmark conditions"
                    )


def validate_provenance(
    info: dict[str, JsonValue],
    tasks: list[dict[str, JsonValue]],
    declaration: ImportDeclaration,
    source_sha256: str,
) -> TaskManifest:
    """Check the export against the pin and explicitly authorized development scope."""
    expected = (TAU_COMMIT, TAU_FRAME, TAU_DATASET, TAU_BINDING, "en", "retail", "text")
    if (
        declaration.upstream_commit,
        declaration.benchmark_revision,
        declaration.dataset_revision,
        declaration.locale_binding_sha256,
        declaration.locale,
        declaration.domain,
        declaration.mode,
    ) != expected:
        raise ValueError("import declaration differs from the approved Tau text pin")
    if declaration.expected_source_sha256 is not None and (
        declaration.expected_source_sha256 != source_sha256
    ):
        raise ValueError("source bytes do not match the operator-supplied SHA-256")
    if info.get("git_commit") != TAU_COMMIT:
        raise ValueError("recorded upstream commit differs from the approved Tau text pin")

    benchmark = _require_object(info.get("benchmark"), "recorded benchmark")
    if (
        benchmark.get("benchmark_version"),
        benchmark.get("frame_revision"),
        benchmark.get("binding_revision"),
        benchmark.get("language"),
        benchmark.get("domain"),
    ) != (TAU_FRAME, TAU_DATASET, TAU_BINDING, "en", "retail"):
        raise ValueError("recorded benchmark identity differs from the approved Tau text pin")
    env = _require_object(info.get("environment_info"), "recorded environment")
    if info.get("language") != "en" or env.get("domain_name") != "retail":
        raise ValueError("recorded run language or domain differs from the approved cell")

    conditions = _require_object(benchmark.get("conditions"), "benchmark conditions")
    if (
        not conditions
        or "audio_native_config" in conditions
        or info.get("audio_native_config") is not None
        or info.get("voice_instruction_prompt_version") is not None
        or info.get("pack_extension") is not None
        or info.get("localize_db") is False
        or conditions.get("mode", "text") != "text"
        or info.get("mode", "text") != "text"
    ):
        raise ValueError("only benchmark half-duplex text with its released locale is supported")
    condition_sha256 = _native_digest(conditions)
    if benchmark.get("condition_fingerprint") != condition_sha256:
        raise ValueError("recorded benchmark condition fingerprint does not match its conditions")
    _check_condition_copies(conditions, info)
    trials = benchmark.get("trials")
    if (
        not isinstance(trials, list)
        or not trials
        or any(type(trial) is not int or trial != index for index, trial in enumerate(trials))
    ):
        raise ValueError("recorded benchmark trial indices must be consecutive from zero")
    count = info.get("num_trials")
    if "num_trials" in info and (type(count) is not int or count != len(trials)):
        raise ValueError("recorded trial count conflicts with benchmark metadata")

    native = declaration.source_kind == "native_export"
    artifacts = info.get("language_artifacts")
    if artifacts is not None or native:
        artifacts = _require_object(artifacts, "recorded locale artifacts")
        if any(artifacts.get(key) != value for key, value in _RETAIL_ARTIFACTS.items()):
            raise ValueError("recorded locale artifacts differ from the approved binding")
    canonical = _require_ids(benchmark.get("canonical_task_ids"), "canonical population")
    population_sha256 = _native_digest(list(canonical))
    if native and population_sha256 != _RETAIL_POPULATION_SHA256:
        raise ValueError("recorded canonical population differs from the pinned retail subset")
    selected = _require_ids(benchmark.get("selected_task_ids"), "selected tasks")
    selected_set = set(selected)
    if tuple(task_id for task_id in canonical if task_id in selected_set) != selected:
        raise ValueError("selected tasks must be an ordered subset of the canonical population")
    allowed = set(declaration.task_ids)
    if not selected_set <= allowed or not allowed <= set(canonical):
        raise ValueError(
            "selected tasks and development allowlist must belong to the approved scope"
        )

    by_id: dict[str, dict[str, JsonValue]] = {}
    for task in tasks:
        (task_id,) = _require_ids([task.get("id")], "embedded task")
        if task_id in by_id:
            raise ValueError("embedded tasks contain a duplicate task ID")
        by_id[task_id] = task
    if by_id.keys() != selected_set:
        raise ValueError("embedded task inventory must match the scoped selected tasks")
    if info.get("language_tasks") is not None:
        language_tasks = _require_object(info["language_tasks"], "recorded task language contexts")
        if not language_tasks.keys() <= selected_set:
            raise ValueError("recorded task language contexts include an unselected task")
        for task_id, context in language_tasks.items():
            _validate_context(context, by_id[task_id], native=native)

    return TaskManifest(
        benchmark="tau-bench",
        benchmark_revision=TAU_FRAME,
        upstream_commit=TAU_COMMIT,
        dataset_revision=TAU_DATASET,
        domain="retail",
        locale="en",
        locale_binding_sha256=TAU_BINDING,
        authorized_task_ids=tuple(sorted(allowed)),
        trials=tuple(range(len(trials))),
        tasks=tuple(
            ManifestTask(task_id=task_id, task_input_digest=_task_input_digest(by_id[task_id]))
            for task_id in selected
        ),
        provenance=SourceProvenance(
            source_kind=declaration.source_kind,
            source_sha256=source_sha256,
            expected_source_sha256=declaration.expected_source_sha256,
            benchmark_conditions_sha256=condition_sha256,
            canonical_population_sha256=population_sha256,
            frozen_population_verified=native,
            locale_artifact_digests_matched=True if artifacts is not None else None,
        ),
    )


def validate_simulation_provenance(
    simulation: dict[str, JsonValue], task: dict[str, JsonValue], manifest: TaskManifest
) -> None:
    """Check optional native attempt assertions without inventing absent metadata."""
    task_id = simulation.get("task_id")
    if task_id != task.get("id") or not any(row.task_id == task_id for row in manifest.tasks):
        raise ValueError("attempt task ID does not match the authorized task manifest")
    trial = simulation.get("trial")
    if trial is not None and (type(trial) is not int or trial not in manifest.trials):
        raise ValueError("attempt trial is outside the recorded benchmark trial indices")
    if simulation.get("language_context") is not None:
        _validate_context(
            simulation["language_context"],
            task,
            native=manifest.provenance.source_kind == "native_export",
        )
