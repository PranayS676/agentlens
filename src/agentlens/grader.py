"""Grade the simulated ledger and final reply without consulting harness logic."""

from dataclasses import asdict
from hashlib import sha256
from typing import Self
from uuid import UUID

from pydantic import model_validator

from agentlens.artifacts import ArtifactStore, content_digest
from agentlens.fixture import Execution, Order, RefundRequest, Reply
from agentlens.models import (
    GradingEvidenceRef,
    Outcome,
    RawTrace,
    Record,
    Slug,
    TaskRef,
    Trace,
    normalize,
)

EVALUATOR_ID = "fixture-state-and-message"
EVALUATOR_VERSION = "1"


class GradingEvidence(Record):
    """Evaluator-side snapshot of the data needed to recompute a fixture grade."""

    trace_id: UUID
    task: TaskRef
    request: RefundRequest
    initial_orders: tuple[Order, ...]
    final_orders: tuple[Order, ...]
    reply: Reply
    evaluator_id: Slug = EVALUATOR_ID
    evaluator_version: Slug = EVALUATOR_VERSION

    @model_validator(mode="after")
    def _validate_snapshot(self) -> Self:
        for orders in (self.initial_orders, self.final_orders):
            if len({order.order_id for order in orders}) != len(orders):
                raise ValueError("duplicate order identity in grading evidence")
            for order in orders:
                if (
                    not order.order_id
                    or min(order.permitted_amount_cents, order.refunded_cents, order.state_revision)
                    < 0
                ):
                    raise ValueError("invalid ledger record in grading evidence")
        if not self.request.order_id or not self.reply.order_id:
            raise ValueError("missing order identity in grading evidence")
        if self.request.amount_cents < 0 or self.reply.amount_cents < 0:
            raise ValueError("negative refund amount in grading evidence")
        return self


def capture_evidence(execution: Execution, task: TaskRef, trace_id: UUID) -> GradingEvidence:
    return GradingEvidence(
        trace_id=trace_id,
        task=task,
        request=execution.request,
        initial_orders=execution.initial_orders,
        final_orders=execution.final_orders,
        reply=execution.reply,
    )


def evidence_link(evidence: GradingEvidence, ref: str) -> GradingEvidenceRef:
    return GradingEvidenceRef(
        ref=ref,
        sha256=content_digest(evidence),
        task_input_digest=content_digest(asdict(evidence.request)),
        initial_state_digest=content_digest([asdict(order) for order in evidence.initial_orders]),
        dataset_revision=evidence.task.revision,
        evaluator_id=evidence.evaluator_id,
        evaluator_version=evidence.evaluator_version,
    )


def grade_evidence(evidence: GradingEvidence, link: GradingEvidenceRef) -> Outcome:
    if (evidence.evaluator_id, evidence.evaluator_version) != (EVALUATOR_ID, EVALUATOR_VERSION):
        raise ValueError("unsupported evaluator identity in grading evidence")
    if evidence_link(evidence, link.ref) != link:
        raise ValueError("grading evidence does not match its recorded identity")
    return _grade(
        evidence.request,
        evidence.initial_orders,
        evidence.final_orders,
        evidence.reply,
        evidence.trace_id,
        link,
    )


def regrade(store: ArtifactStore, trace: Trace, outcome: Outcome | None = None) -> Outcome:
    """Recompute a grade from linked files and optionally verify the old outcome."""
    link = trace.grading_evidence
    if link is None:
        raise ValueError("trace has no grading evidence link")
    if outcome is not None and (
        outcome.trace_id != trace.trace_id or outcome.grading_evidence != link
    ):
        raise ValueError("outcome does not link to the same grading evidence")

    payload = store.read_bytes(link.ref)
    if sha256(payload).hexdigest() != link.sha256:
        raise ValueError("grading evidence checksum mismatch")
    evidence = GradingEvidence.model_validate_json(payload)
    if evidence.trace_id != trace.trace_id or evidence.task.task_key != trace.task_key:
        raise ValueError("grading evidence belongs to a different execution or task")

    task_input = store.read_bytes(evidence.task.public_input_ref)
    if sha256(task_input).hexdigest() != link.task_input_digest:
        raise ValueError("grading evidence disagrees with the persisted task input")

    raw = RawTrace.model_validate_json(store.read_bytes(trace.raw_artifact_ref))
    if raw.task != evidence.task or raw.initial_state_digest != link.initial_state_digest:
        raise ValueError("grading evidence disagrees with the recorded task or initial state")
    final_digest = content_digest([asdict(order) for order in evidence.final_orders])
    if raw.final_state_digest != final_digest:
        raise ValueError("grading evidence disagrees with the recorded final state")
    if normalize(raw, trace.raw_artifact_ref, link) != trace:
        raise ValueError("normalized trace disagrees with the raw execution")
    replies = [
        event
        for event in raw.events
        if event.event_type == "message" and event.name == "final_response"
    ]
    if (raw.capture_completeness == "complete" and len(replies) != 1) or len(replies) > 1:
        raise ValueError("raw execution has an inconsistent final response")
    if replies and replies[0].status != "ok":
        raise ValueError("observed final response was not successfully delivered")
    if replies and (
        replies[0].order_id,
        replies[0].amount_cents,
        replies[0].claim,
    ) != (evidence.reply.order_id, evidence.reply.amount_cents, evidence.reply.claim):
        raise ValueError("grading evidence disagrees with the observed final response")

    result = grade_evidence(evidence, link)
    if outcome is not None and result != outcome:
        raise ValueError("persisted outcome does not match the recomputed grade")
    return result


def grade(execution: Execution, trace_id: UUID) -> Outcome:
    """Grade an in-memory fixture execution without requiring persisted evidence."""
    return _grade(
        execution.request,
        execution.initial_orders,
        execution.final_orders,
        execution.reply,
        trace_id,
    )


def _grade(
    request: RefundRequest,
    initial_orders: tuple[Order, ...],
    final_orders: tuple[Order, ...],
    reply: Reply,
    trace_id: UUID,
    link: GradingEvidenceRef | None = None,
) -> Outcome:
    initial = {order.order_id: order for order in initial_orders}
    final = {order.order_id: order for order in final_orders}
    requested_order = initial.get(request.order_id)
    if requested_order is None:
        return Outcome(
            trace_id=trace_id,
            task_success=None,
            native_score=None,
            rubric={"requested_refund_state": None, "truthful_response": None},
            state_verified=None,
            error="requested order is missing from the grading fixture",
            grading_evidence=link,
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
        grading_evidence=link,
    )
