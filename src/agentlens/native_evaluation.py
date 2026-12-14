"""Protected native evaluation records and coverage inspection for Tau text imports."""

from collections import Counter
from collections.abc import Mapping
from typing import Literal
from uuid import UUID

from pydantic import JsonValue

from .artifacts import content_digest
from .models import Record, Reference
from .trace_contracts import Pointer

Availability = Literal["reported", "absent", "invalid"]
Integrity = Literal["complete", "incomplete", "unknown", "not_applicable"]
ModeSource = Literal["recorded", "caller_declared", "unknown"]

_BASES = {"DB", "ACTION", "ENV_ASSERTION", "COMMUNICATE", "NL_ASSERTION"}
_NORMAL_STOPS = {"agent_stop", "user_stop"}
_EARLY_STOPS = {
    "max_steps",
    "timeout",
    "too_many_errors",
    "agent_error",
    "user_error",
    "infrastructure_error",
    "context_window_exceeded",
    "unexpected_error",
}
_CHECK_GROUPS = {
    "ACTION": ("actions", "action_checks", "action", "action_match", "action_reward"),
    "ENV_ASSERTION": ("env_assertions", "env_assertions", "env_assertion", "met", "reward"),
    "COMMUNICATE": ("communicate_info", "communicate_checks", "info", "met", None),
    "NL_ASSERTION": ("nl_assertions", "nl_assertions", "nl_assertion", "met", None),
}
_FIXED_MODE_BASES = {
    "env": {"DB", "ENV_ASSERTION"},
    "action": {"ACTION"},
    "communicate": {"COMMUNICATE"},
    "nl_assertions": {"NL_ASSERTION"},
    "all_ignore_basis": {"DB", "ENV_ASSERTION", "ACTION", "COMMUNICATE"},
    "all_with_nl_assertions_ignore_basis": _BASES,
}
_AGGREGATE_MODES = {"all", "all_with_nl_assertions"}


class NativeEvaluator(Record):
    """Recorded configuration is preserved without resolving provider defaults."""

    evaluator_id: Literal["tau2-native"] = "tau2-native"
    recorded_producer_commit: str | None
    evaluation_type: str | None
    evaluation_type_source: ModeSource
    declared_evaluation_type: str | None
    recorded_configuration: dict[str, JsonValue]


class ComponentCoverage(Record):
    """Structural completeness of check rows, independent of their verdicts."""

    component: str
    status: Integrity
    expected: int | None
    observed: int | None
    missing: int = 0
    duplicate: int = 0
    unmatched: int = 0
    malformed: int = 0


class NativeEvaluation(Record):
    """Evaluator-only artifact. Never pass this model to a harness projection."""

    trace_id: UUID
    source_ref: Reference
    source_pointer: Pointer = ""
    native_reward: float | None
    native_reward_basis: tuple[str, ...] | None
    native_record: JsonValue
    evaluator: NativeEvaluator
    termination: str | None
    availability: Availability
    integrity: Integrity
    component_coverage: tuple[ComponentCoverage, ...]
    issues: tuple[str, ...]
    behavioral_verdict: None = None


def _score(value: JsonValue) -> float | None:
    if isinstance(value, (float, int)) and not isinstance(value, bool) and 0 <= value <= 1:
        return float(value)
    return None


def _basis(value: JsonValue) -> tuple[str, ...] | None:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return tuple(item for item in value if isinstance(item, str))
    return None


def _components_for_mode(mode: str | None, basis: tuple[str, ...] | None) -> set[str]:
    if mode in _AGGREGATE_MODES:
        components = {"DB", "ENV_ASSERTION", "ACTION"}
        components.update(set(basis or ()) & {"NL_ASSERTION", "COMMUNICATE"})
        if mode == "all_with_nl_assertions":
            components.add("NL_ASSERTION")
        return components
    if mode in _FIXED_MODE_BASES:
        return _FIXED_MODE_BASES[mode]
    # An omitted evaluation type supplies no evidence that ungated diagnostics ran.
    return set(basis or ()) & _BASES


def _check_identity(component: str, item: JsonValue) -> str | None:
    if component in {"NL_ASSERTION", "COMMUNICATE"}:
        return item if isinstance(item, str) else None
    if not isinstance(item, dict):
        return None
    if component == "ACTION":
        action_id = item.get("action_id")
        if (
            not isinstance(action_id, str)
            or not isinstance(item.get("name"), str)
            or not isinstance(item.get("arguments"), dict)
        ):
            return None
        return content_digest(
            {
                "action_id": action_id,
                "name": item["name"],
                "arguments": item["arguments"],
                "requestor": item.get("requestor", "assistant"),
                "compare_args": item.get("compare_args"),
            }
        )
    if (
        not isinstance(item.get("func_name"), str)
        or not isinstance(item.get("arguments"), dict)
        or not isinstance(item.get("env_type"), str)
    ):
        return None
    return content_digest(
        {
            "func_name": item["func_name"],
            "arguments": item["arguments"],
            "env_type": item["env_type"],
            "assert_value": item.get("assert_value", True),
        }
    )


def _expected_checks(
    component: str, criteria: Mapping[str, JsonValue], key: str
) -> Counter[str] | None:
    if key not in criteria:
        return None
    expected = criteria[key]
    if expected is None:
        return Counter()
    if not isinstance(expected, list):
        return None
    counts: Counter[str] = Counter()
    for item in expected:
        identity = _check_identity(component, item)
        if identity is None:
            return None
        counts[identity] += 1
    return counts


def _inspect_group(
    component: str,
    criteria: Mapping[str, JsonValue],
    reward: Mapping[str, JsonValue],
) -> ComponentCoverage:
    expected_key, row_key, identity_key, verdict_key, score_key = _CHECK_GROUPS[component]
    expected = _expected_checks(component, criteria, expected_key)
    rows = reward.get(row_key)
    counts: Counter[str] = Counter()
    malformed = 0
    if isinstance(rows, list):
        observed: int | None = len(rows)
        for row in rows:
            if not isinstance(row, dict):
                malformed += 1
                continue
            identity = _check_identity(component, row.get(identity_key))
            if (
                identity is None
                or not isinstance(row.get(verdict_key), bool)
                or (score_key is not None and _score(row.get(score_key)) is None)
            ):
                malformed += 1
                continue
            counts[identity] += 1
    else:
        observed = None
        malformed = int(rows is not None)

    if expected is None:
        return ComponentCoverage(
            component=component,
            status="incomplete" if malformed else "unknown",
            expected=None,
            observed=observed,
            malformed=malformed,
        )
    missing = sum((expected - counts).values())
    surplus = counts - expected
    duplicates = sum(max(0, amount - max(1, expected[key])) for key, amount in counts.items())
    unmatched = sum(amount for key, amount in surplus.items() if key not in expected)
    return ComponentCoverage(
        component=component,
        status="incomplete" if missing or duplicates or unmatched or malformed else "complete",
        expected=sum(expected.values()),
        observed=observed,
        missing=missing,
        duplicate=duplicates,
        unmatched=unmatched,
        malformed=malformed,
    )


def _evaluator(info: Mapping[str, JsonValue], declared: str | None) -> NativeEvaluator:
    recorded = info.get("evaluation_type")
    producer = info.get("git_commit")
    mode_source: ModeSource = "unknown"
    if isinstance(recorded, str):
        mode_source = "recorded"
    elif declared is not None:
        mode_source = "caller_declared"
    config = {
        key: info[key]
        for key in (
            "evaluation_type",
            "communicate_scoring",
            "strict_replay",
            "evaluator_config",
            "language_artifacts",
            "environment_info",
            "domain_tools_version",
        )
        if key in info
    }
    benchmark = info.get("benchmark")
    if isinstance(benchmark, dict):
        for key in ("conditions", "condition_fingerprint"):
            if key in benchmark:
                config[f"benchmark_{key}"] = benchmark[key]
    return NativeEvaluator(
        recorded_producer_commit=producer if isinstance(producer, str) else None,
        evaluation_type=recorded if isinstance(recorded, str) else declared,
        evaluation_type_source=mode_source,
        declared_evaluation_type=declared,
        recorded_configuration=config,
    )


def extract_native_evaluation(
    reward_info: JsonValue,
    task: Mapping[str, JsonValue],
    info: Mapping[str, JsonValue],
    *,
    trace_id: UUID,
    termination: str | None,
    source_ref: str,
    source_pointer: str = "",
    evaluation_type: str | None = None,
) -> NativeEvaluation:
    """Preserve the native record and validate check coverage without regrading."""
    evaluator = _evaluator(info, evaluation_type)
    issues = []
    if (
        evaluator.evaluation_type_source == "recorded"
        and evaluation_type is not None
        and evaluator.evaluation_type != evaluation_type
    ):
        issues.append("evaluation_type_conflict")
    mode = evaluator.evaluation_type
    if mode is not None and mode not in _AGGREGATE_MODES and mode not in _FIXED_MODE_BASES:
        issues.append("unsupported_native_evaluation_type")

    reward = reward_info if isinstance(reward_info, dict) else {}
    score = _score(reward.get("reward"))
    native_basis = _basis(reward.get("reward_basis"))
    availability: Availability = "absent"
    if reward_info is not None:
        availability = "reported" if score is not None else "invalid"
        if score is None:
            issues.append("invalid_native_reward")
    if reward.get("reward_basis") is not None and (
        native_basis is None
        or set(native_basis) - _BASES
        or len(set(native_basis)) != len(native_basis)
    ):
        issues.append("invalid_native_reward_basis")

    integrity: Integrity = "unknown"
    coverage = []
    if reward_info is not None and termination in _EARLY_STOPS:
        integrity = "not_applicable"
    elif reward_info is not None and termination in _NORMAL_STOPS:
        criteria = task.get("evaluation_criteria")
        if isinstance(criteria, dict):
            task_basis = _basis(criteria.get("reward_basis"))
            if mode in _AGGREGATE_MODES and task_basis is not None:
                if native_basis is None:
                    issues.append("missing_native_reward_basis")
                elif set(native_basis) != set(task_basis):
                    issues.append("native_reward_basis_mismatch")
            gating_basis = (
                task_basis if mode in _AGGREGATE_MODES and task_basis is not None else native_basis
            )
            required = _components_for_mode(mode, gating_basis)
            if "DB" in required or reward.get("db_check") is not None:
                db = reward.get("db_check")
                valid = (
                    isinstance(db, dict)
                    and isinstance(db.get("db_match"), bool)
                    and _score(db.get("db_reward")) is not None
                )
                coverage.append(
                    ComponentCoverage(
                        component="DB",
                        status="complete" if valid else "incomplete",
                        expected=1,
                        observed=1 if db is not None else None,
                        missing=int(db is None),
                        malformed=int(db is not None and not valid),
                    )
                )
            for component, (_, row_key, _, _, _) in _CHECK_GROUPS.items():
                if component in required or reward.get(row_key) is not None:
                    coverage.append(_inspect_group(component, criteria, reward))
            if any(entry.status == "incomplete" for entry in coverage):
                integrity = "incomplete"
            elif (
                mode is not None
                and required
                and coverage
                and all(entry.status == "complete" for entry in coverage)
            ):
                integrity = "complete"
        elif "evaluation_criteria" in task and criteria is None:
            integrity = "not_applicable"

    return NativeEvaluation(
        trace_id=trace_id,
        source_ref=source_ref,
        source_pointer=source_pointer,
        native_reward=score,
        native_reward_basis=native_basis,
        native_record=reward_info,
        evaluator=evaluator,
        termination=termination,
        availability=availability,
        integrity="incomplete" if issues else integrity,
        component_coverage=tuple(coverage),
        issues=tuple(issues),
    )
