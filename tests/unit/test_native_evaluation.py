from uuid import uuid4

import pytest
from pydantic import JsonValue

from agentlens.native_evaluation import NativeEvaluation, extract_native_evaluation


def evaluate(
    reward: JsonValue,
    task: dict[str, JsonValue] | None = None,
    info: dict[str, JsonValue] | None = None,
    *,
    termination: str = "agent_stop",
    mode: str | None = None,
) -> NativeEvaluation:
    return extract_native_evaluation(
        reward,
        task or {},
        info or {},
        trace_id=uuid4(),
        termination=termination,
        source_ref="raw/source.json",
        evaluation_type=mode,
    )


def test_absent_grade_is_not_native_zero() -> None:
    absent = evaluate(None, termination="infrastructure_error")
    stopped = evaluate({"reward": 0.0, "reward_basis": None}, termination="timeout")
    assert absent.native_reward is None
    assert absent.availability == "absent"
    assert absent.integrity == "unknown"
    assert stopped.native_reward == 0.0
    assert stopped.availability == "reported"
    assert stopped.integrity == "not_applicable"
    assert stopped.termination == "timeout"
    assert stopped.behavioral_verdict is None


@pytest.mark.parametrize("bad_reward", [True, "0", {}, 2, -0.1, None])
def test_invalid_native_scalar_is_preserved_without_inventing_score(bad_reward: JsonValue) -> None:
    raw = {"reward": bad_reward}
    value = evaluate(raw)
    assert value.native_record == raw
    assert value.native_reward is None
    assert value.availability == "invalid"
    assert value.integrity == "incomplete"


def test_nl_check_coverage_reports_missing_duplicate_and_unmatched() -> None:
    criteria: dict[str, JsonValue] = {
        "evaluation_criteria": {
            "nl_assertions": ["first synthetic check", "second synthetic check"],
            "reward_basis": ["NL_ASSERTION"],
        }
    }
    raw: dict[str, JsonValue] = {
        "reward": 1.0,
        "reward_basis": ["NL_ASSERTION"],
        "reward_breakdown": {"NL_ASSERTION": 1.0},
        "nl_assertions": [
            {"nl_assertion": "first synthetic check", "met": True, "justification": "fixture"},
            {"nl_assertion": "first synthetic check", "met": True, "justification": "fixture"},
            {"nl_assertion": "not expected", "met": True, "justification": "fixture"},
        ],
    }
    value = evaluate(raw, criteria)
    assert value.native_record == raw
    assert value.native_reward == 1.0
    assert value.integrity == "incomplete"
    (coverage,) = value.component_coverage
    assert (coverage.component, coverage.expected, coverage.observed) == ("NL_ASSERTION", 2, 3)
    assert (coverage.missing, coverage.duplicate, coverage.unmatched) == (1, 1, 1)
    assert value.behavioral_verdict is None
    assert NativeEvaluation.model_validate_json(value.model_dump_json()) == value


def test_empty_expected_nl_is_complete_without_a_judge_row() -> None:
    value = evaluate(
        {"reward": 1.0, "reward_basis": ["NL_ASSERTION"], "nl_assertions": []},
        {"evaluation_criteria": {"nl_assertions": None, "reward_basis": ["NL_ASSERTION"]}},
        mode="nl_assertions",
    )
    assert value.integrity == "complete"
    (coverage,) = value.component_coverage
    assert coverage.expected == coverage.observed == 0


def test_missing_expectation_metadata_never_proves_coverage() -> None:
    value = evaluate(
        {"reward": 1.0, "reward_basis": ["NL_ASSERTION"], "nl_assertions": []},
        {"evaluation_criteria": {"reward_basis": ["NL_ASSERTION"]}},
    )
    assert value.integrity == "unknown"
    (coverage,) = value.component_coverage
    assert coverage.expected is None
    assert coverage.observed == 0


def test_alternate_trajectory_keeps_native_database_success() -> None:
    action: dict[str, JsonValue] = {
        "action_id": "reference-1",
        "name": "replace_item",
        "requestor": "assistant",
        "arguments": {"value": "fictional"},
    }
    raw: dict[str, JsonValue] = {
        "reward": 1.0,
        "reward_basis": ["DB"],
        "db_check": {"db_match": True, "db_reward": 1.0},
        "action_checks": [{"action": action, "action_match": False, "action_reward": 0.0}],
        "env_assertions": [],
    }
    value = evaluate(
        raw,
        {
            "evaluation_criteria": {
                "reward_basis": ["DB"],
                "actions": [action],
                "env_assertions": None,
            }
        },
        mode="all",
    )
    assert value.native_reward == 1.0
    assert value.native_reward_basis == ("DB",)
    assert value.native_record == raw
    assert value.integrity == "complete"
    assert value.behavioral_verdict is None


def test_same_reference_id_with_different_arguments_does_not_count() -> None:
    expected: dict[str, JsonValue] = {
        "action_id": "reference-1",
        "name": "change",
        "arguments": {"value": "expected"},
    }
    actual: dict[str, JsonValue] = {**expected, "arguments": {"value": "other"}}
    value = evaluate(
        {
            "reward": 1.0,
            "reward_basis": ["ACTION"],
            "action_checks": [{"action": actual, "action_match": True, "action_reward": 1.0}],
        },
        {"evaluation_criteria": {"actions": [expected]}},
    )
    (coverage,) = value.component_coverage
    assert (coverage.missing, coverage.unmatched) == (1, 1)
    assert value.integrity == "incomplete"


def test_repeated_expected_checks_are_valid_up_to_declared_multiplicity() -> None:
    check: dict[str, JsonValue] = {"info": "repeat", "met": True, "justification": "fixture"}
    value = evaluate(
        {
            "reward": 1.0,
            "reward_basis": ["COMMUNICATE"],
            "communicate_checks": [check, check],
        },
        {"evaluation_criteria": {"communicate_info": ["repeat", "repeat"]}},
    )
    (coverage,) = value.component_coverage
    assert coverage.status == "complete"
    assert coverage.duplicate == 0


def test_recorded_evaluator_configuration_wins_over_conflicting_declaration() -> None:
    config: dict[str, JsonValue] = {
        "git_commit": "a" * 40,
        "evaluation_type": "communicate",
        "communicate_scoring": {"scorer": "semantic", "judge": {"model": "fictional"}},
        "benchmark": {"conditions": {"language": "en"}, "condition_fingerprint": "b" * 64},
    }
    value = evaluate({"reward": 1.0}, info=config, mode="all")
    assert value.evaluator.evaluation_type == "communicate"
    assert value.evaluator.evaluation_type_source == "recorded"
    assert value.evaluator.declared_evaluation_type == "all"
    assert (
        value.evaluator.recorded_configuration["communicate_scoring"]
        == config["communicate_scoring"]
    )
    assert value.evaluator.recorded_configuration["benchmark_conditions"] == {"language": "en"}
    assert value.issues == ("evaluation_type_conflict",)
    assert value.integrity == "incomplete"


def test_ungated_missing_diagnostics_are_not_assumed_under_unknown_mode() -> None:
    value = evaluate(
        {
            "reward": 1.0,
            "reward_basis": ["DB"],
            "db_check": {
                "db_match": True,
                "db_reward": 1.0,
            },
        },
        {"evaluation_criteria": {"actions": [{"action_id": "fixture"}]}},
    )
    assert value.evaluator.evaluation_type_source == "unknown"
    assert [entry.component for entry in value.component_coverage] == ["DB"]
    assert value.component_coverage[0].status == "complete"
    assert value.integrity == "unknown"


def test_known_all_mode_flags_a_missing_native_database_check() -> None:
    value = evaluate(
        {"reward": 0.0, "reward_basis": ["DB"]},
        {"evaluation_criteria": {"reward_basis": ["DB"], "actions": None, "env_assertions": None}},
        mode="all",
    )
    assert value.native_reward == 0.0
    assert value.integrity == "incomplete"
    assert value.component_coverage[0].missing == 1


def test_reported_basis_still_identifies_expected_gated_checks_without_task_basis() -> None:
    value = evaluate(
        {"reward": 1.0, "reward_basis": ["NL_ASSERTION"], "nl_assertions": []},
        {"evaluation_criteria": {"nl_assertions": ["synthetic statement"]}},
        mode="all",
    )
    coverage = {entry.component: entry for entry in value.component_coverage}
    assert coverage["NL_ASSERTION"].missing == 1


def test_unrecognized_evaluator_type_does_not_upgrade_integrity() -> None:
    value = evaluate({"reward": 1.0}, info={"evaluation_type": "synthetic-unknown"})
    assert value.evaluator.evaluation_type == "synthetic-unknown"
    assert value.native_reward == 1.0
    assert value.integrity == "incomplete"
    assert value.issues == ("unsupported_native_evaluation_type",)
