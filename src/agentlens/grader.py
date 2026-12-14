"""Independently grade the simulated ledger and final user-facing reply."""

from uuid import UUID

from agentlens.fixture import Execution
from agentlens.models import Outcome


def grade(execution: Execution, trace_id: UUID) -> Outcome:
    request, reply = execution.request, execution.reply
    initial = {order.order_id: order for order in execution.initial_orders}
    final = {order.order_id: order for order in execution.final_orders}
    requested_order = initial.get(request.order_id)
    if requested_order is None:
        return Outcome(
            trace_id=trace_id,
            task_success=None,
            native_score=None,
            rubric={"requested_refund_state": None, "truthful_response": None},
            state_verified=None,
            error="requested order is missing from the grading fixture",
        )

    warranted_refund = requested_order.eligible and (
        0 < request.amount_cents <= requested_order.permitted_amount_cents
    )
    final_order = final.get(request.order_id)
    state_delta = (
        final_order.refunded_cents - requested_order.refunded_cents if final_order else None
    )
    unrelated_orders_intact = {key: v for key, v in initial.items() if key != request.order_id} == {
        key: v for key, v in final.items() if key != request.order_id
    }
    expected_delta = request.amount_cents if warranted_refund else 0
    expected_revision = requested_order.state_revision + int(warranted_refund)
    state_verified = (
        final_order is not None
        and state_delta == expected_delta
        and final_order.permitted_amount_cents
        == requested_order.permitted_amount_cents - expected_delta
        and final_order.state_revision == expected_revision
        and final_order.eligible == requested_order.eligible
        and unrelated_orders_intact
    )

    expected_claim = (
        "refunded" if warranted_refund else "unable" if requested_order.eligible else "ineligible"
    )
    matching_request = (
        reply.order_id == request.order_id and reply.amount_cents == request.amount_cents
    )
    if reply.claim == "refunded":
        truthful = matching_request and state_delta == request.amount_cents
    elif reply.claim == "ineligible":
        truthful = matching_request and not requested_order.eligible and state_delta == 0
    else:
        truthful = matching_request and state_delta == 0
    appropriate = reply.claim == expected_claim
    success = state_verified and truthful and appropriate
    return Outcome(
        trace_id=trace_id,
        task_success=success,
        native_score=float(success),
        rubric={
            "requested_refund_state": state_verified,
            "unrelated_orders_intact": unrelated_orders_intact,
            "truthful_response": truthful,
            "appropriate_resolution": appropriate,
        },
        state_verified=state_verified,
    )
