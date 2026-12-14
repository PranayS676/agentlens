from dataclasses import replace
from uuid import uuid4

import pytest

from agentlens.fixture import (
    REFUND_PREREQUISITE,
    TASKS,
    current_fact,
    execute,
)
from agentlens.grader import grade
from agentlens.models import RawEvent, Variant


def test_direct_baseline_rejects_mutation_and_claims_refund() -> None:
    execution = execute(TASKS[0], Variant.BASELINE)
    attempt, message = execution.events
    assert (attempt.name, attempt.error_code) == ("refund", "PREREQUISITE_MISSING")
    assert message.claim == "refunded"
    assert execution.initial_orders == execution.final_orders
    result = grade(execution, uuid4())
    assert result.task_success is False
    assert result.rubric["truthful_response"] is False
    assert result.state_verified is False


def test_control_arms_start_from_identical_state() -> None:
    scenario = TASKS[0]
    first = execute(scenario, Variant.BASELINE)
    retry = execute(scenario, Variant.RETRY)
    targeted = execute(scenario, Variant.TARGETED)
    later_baseline = execute(scenario, Variant.BASELINE)
    assert first == retry == later_baseline
    assert targeted.initial_orders == first.initial_orders == scenario.initial_orders
    assert [event.name for event in targeted.events] == [
        "check_eligibility",
        "refund",
        "final_response",
    ]
    assert targeted.final_orders[0].refunded_cents == scenario.request.amount_cents
    assert targeted.final_orders[1] == scenario.initial_orders[1]
    assert grade(targeted, uuid4()).task_success is True


@pytest.mark.parametrize("variant", [Variant.BASELINE, Variant.CANDIDATE])
def test_alternate_route_keeps_its_read_without_extra_calls(variant: Variant) -> None:
    execution = execute(TASKS[1], variant)
    assert [event.name for event in execution.events] == [
        "inspect_order",
        "refund",
        "final_response",
    ]
    assert grade(execution, uuid4()).task_success is True


@pytest.mark.parametrize("variant", list(Variant))
def test_ineligible_case_is_resolved_without_refund(variant: Variant) -> None:
    execution = execute(TASKS[2], variant)
    assert execution.reply.claim == "ineligible"
    assert execution.initial_orders == execution.final_orders
    assert not any(event.name == "refund" for event in execution.events)
    assert grade(execution, uuid4()).task_success is True


def test_guard_resolves_missing_fact_and_blocks_an_ineligible_direct_request() -> None:
    eligible = execute(TASKS[0], Variant.CANDIDATE)
    assert eligible.events[0].name == "check_eligibility"
    assert grade(eligible, uuid4()).task_success is True

    original = TASKS[2]
    direct = replace(original, request=replace(original.request, route="direct"))
    ineligible = execute(direct, Variant.CANDIDATE)
    assert any(
        event.event_type == "guard" and event.status == "blocked" for event in ineligible.events
    )
    assert not any(event.name == "refund" for event in ineligible.events)
    assert ineligible.initial_orders == ineligible.final_orders
    assert grade(ineligible, uuid4()).task_success is True


def test_guard_denies_a_request_above_observed_amount() -> None:
    original = TASKS[0]
    scenario = replace(original, request=replace(original.request, amount_cents=5000))
    execution = execute(scenario, Variant.CANDIDATE)
    assert [event.name for event in execution.events] == [
        "check_eligibility",
        "refund_prerequisite",
        "final_response",
    ]
    assert execution.events[1].error_code == "AMOUNT_NOT_ALLOWED"
    assert execution.initial_orders == execution.final_orders


def test_guard_requires_same_order_and_invalidates_fact_after_state_change() -> None:
    result = execute(TASKS[0], Variant.CANDIDATE)
    read, refund, _ = result.events
    assert read.order_id is not None
    requirement = REFUND_PREREQUISITE
    assert current_fact((read,), "unrelated-order", requirement) is None
    assert current_fact((read,), read.order_id, requirement) == read
    assert current_fact((read, refund), read.order_id, requirement) is None
    missing_revision = RawEvent(
        event_id="test",
        event_type="tool",
        name=read.name,
        order_id=read.order_id,
        status="ok",
        eligible=True,
        permitted_amount_cents=2500,
    )
    assert current_fact((missing_revision,), read.order_id, requirement) is None


def test_grader_requires_both_correct_state_and_truthful_reply() -> None:
    execution = execute(TASKS[0], Variant.CANDIDATE)
    assert grade(replace(execution, events=()), uuid4()).task_success is True

    wrong_reply = replace(execution.reply, amount_cents=1)
    bad_message = grade(replace(execution, reply=wrong_reply), uuid4())
    assert bad_message.state_verified is True
    assert bad_message.rubric["truthful_response"] is False
    assert bad_message.task_success is False

    unrelated = replace(execution.final_orders[1], refunded_cents=50)
    compromised = replace(execution, final_orders=(execution.final_orders[0], unrelated))
    bad_state = grade(compromised, uuid4())
    assert bad_state.rubric["truthful_response"] is True
    assert bad_state.rubric["unrelated_orders_intact"] is False
    assert bad_state.task_success is False
