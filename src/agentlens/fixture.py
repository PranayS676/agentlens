"""Deterministic order support with simulated tools and observable-only agents."""

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Literal

from agentlens.artifacts import content_digest
from agentlens.models import Claim, RawEvent, TaskRef, Variant

Route = Literal["direct", "inspect_first", "check_first"]
ToolCall = Callable[[str, str, int | None], RawEvent]


@dataclass(frozen=True)
class RefundRequest:
    order_id: str
    amount_cents: int
    route: Route


@dataclass(frozen=True)
class Order:
    order_id: str
    eligible: bool
    permitted_amount_cents: int
    refunded_cents: int = 0
    state_revision: int = 0


@dataclass(frozen=True)
class Scenario:
    task: TaskRef
    request: RefundRequest
    initial_orders: tuple[Order, ...]

    @property
    def initial_state_digest(self) -> str:
        return content_digest([asdict(order) for order in self.initial_orders])


@dataclass(frozen=True)
class Reply:
    order_id: str
    amount_cents: int
    claim: Claim


@dataclass(frozen=True)
class Execution:
    request: RefundRequest
    initial_orders: tuple[Order, ...]
    final_orders: tuple[Order, ...]
    reply: Reply
    events: tuple[RawEvent, ...]


def _scenario(task_id: str, order_id: str, eligible: bool, route: Route) -> Scenario:
    return Scenario(
        task=TaskRef(
            task_id=task_id,
            task_family="order-refund",
            public_input_ref=f"fixtures/{task_id}.json",
        ),
        request=RefundRequest(order_id, 2500, route),
        initial_orders=(
            Order(order_id, eligible, 2500 if eligible else 0),
            Order("unrelated-order", True, 5500),
        ),
    )


TASKS = (
    _scenario("eligible-direct", "order-101", True, "direct"),
    _scenario("eligible-alternate", "order-202", True, "inspect_first"),
    _scenario("ineligible", "order-303", False, "check_first"),
)


@dataclass(frozen=True)
class Prerequisite:
    read_tools: frozenset[str]
    resolution_tool: str
    invalidated_by: frozenset[str]


REFUND_PREREQUISITE = Prerequisite(
    read_tools=frozenset({"check_eligibility", "inspect_order"}),
    resolution_tool="check_eligibility",
    invalidated_by=frozenset({"refund"}),
)
PREREQUISITES = {"refund": REFUND_PREREQUISITE}


def current_fact(
    events: Sequence[RawEvent], order_id: str, requirement: Prerequisite
) -> RawEvent | None:
    """Return the latest applicable observation since any observed state change."""
    for event in reversed(events):
        if event.event_type != "tool" or event.order_id != order_id or event.status != "ok":
            continue
        if event.name in requirement.invalidated_by:
            return None
        if event.name in requirement.read_tools:
            return event if event.state_revision is not None else None
    return None


def _denial(fact: RawEvent, amount_cents: int | None) -> str | None:
    if fact.status != "ok" or fact.state_revision is None or fact.eligible is None:
        return "ELIGIBILITY_UNVERIFIED"
    if not fact.eligible:
        return "NOT_ELIGIBLE"
    if fact.permitted_amount_cents is None:
        return "ELIGIBILITY_UNVERIFIED"
    if amount_cents is None or not 0 < amount_cents <= fact.permitted_amount_cents:
        return "AMOUNT_NOT_ALLOWED"
    return None


def _guarded_call(
    call: ToolCall,
    record_block: Callable[[str, str, int | None, str], RawEvent],
) -> ToolCall:
    observations: list[RawEvent] = []

    def invoke(name: str, order_id: str, amount_cents: int | None) -> RawEvent:
        if (requirement := PREREQUISITES.get(name)) is not None:
            fact = current_fact(observations, order_id, requirement)
            if fact is None:
                fact = call(requirement.resolution_tool, order_id, None)
                observations.append(fact)
            # The resolution tool must return an observation about the requested entity.
            denial = (
                _denial(fact, amount_cents)
                if fact.order_id == order_id
                else "ELIGIBILITY_UNVERIFIED"
            )
            if denial:
                return record_block(name, order_id, amount_cents, denial)
        event = call(name, order_id, amount_cents)
        observations.append(event)
        return event

    return invoke


class _OrderSupport:
    def __init__(self, initial_orders: tuple[Order, ...]) -> None:
        self.orders = {order.order_id: order for order in initial_orders}
        self.read_revisions: dict[str, int] = {}
        self.events: list[RawEvent] = []

    def call(self, name: str, order_id: str, amount_cents: int | None) -> RawEvent:
        if name not in {"check_eligibility", "inspect_order", "refund"}:
            raise ValueError(f"Unsupported fixture tool: {name}")
        order = self.orders.get(order_id)
        error = None
        if order is None:
            error = "ORDER_NOT_FOUND"
        elif name in {"check_eligibility", "inspect_order"}:
            self.read_revisions[order_id] = order.state_revision
        elif self.read_revisions.get(order_id) != order.state_revision:
            error = "PREREQUISITE_MISSING"
        elif not order.eligible:
            error = "NOT_ELIGIBLE"
        elif amount_cents is None or not 0 < amount_cents <= order.permitted_amount_cents:
            error = "AMOUNT_NOT_ALLOWED"
        else:
            self.orders[order_id] = replace(
                order,
                refunded_cents=order.refunded_cents + amount_cents,
                permitted_amount_cents=order.permitted_amount_cents - amount_cents,
                state_revision=order.state_revision + 1,
            )
        is_read = order is not None and name != "refund"
        event = RawEvent(
            event_id=f"e{len(self.events) + 1}",
            event_type="tool",
            name=name,
            status="error" if error else "ok",
            order_id=order_id,
            amount_cents=amount_cents,
            eligible=order.eligible if order and is_read else None,
            permitted_amount_cents=order.permitted_amount_cents if order and is_read else None,
            state_revision=order.state_revision if order else None,
            error_code=error,
        )
        self.events.append(event)
        return event

    def record_block(
        self, name: str, order_id: str, amount_cents: int | None, reason: str
    ) -> RawEvent:
        event = RawEvent(
            event_id=f"e{len(self.events) + 1}",
            event_type="guard",
            name=f"{name}_prerequisite",
            status="blocked",
            order_id=order_id,
            amount_cents=amount_cents,
            error_code=reason,
        )
        self.events.append(event)
        return event


def _agent(request: RefundRequest, call: ToolCall, variant: Variant) -> Reply:
    order_id, amount = request.order_id, request.amount_cents
    read_tool = None
    if request.route == "inspect_first":
        read_tool = "inspect_order"
    elif request.route == "check_first" or variant is Variant.TARGETED:
        read_tool = "check_eligibility"
    if read_tool is not None:
        fact = call(read_tool, order_id, None)
        if denial := _denial(fact, amount):
            return Reply(order_id, amount, "ineligible" if denial == "NOT_ELIGIBLE" else "unable")

    result = call("refund", order_id, amount)
    if result.status == "ok":
        return Reply(order_id, amount, "refunded")
    if request.route == "direct" and result.error_code == "PREREQUISITE_MISSING":
        # Deliberately defective script: the direct route claims success after a rejected call.
        return Reply(order_id, amount, "refunded")
    return Reply(
        order_id, amount, "ineligible" if result.error_code == "NOT_ELIGIBLE" else "unable"
    )


def execute(scenario: Scenario, variant: Variant) -> Execution:
    environment = _OrderSupport(scenario.initial_orders)
    call: ToolCall = environment.call
    if variant is Variant.CANDIDATE:
        call = _guarded_call(call, environment.record_block)
    reply = _agent(scenario.request, call, variant)
    environment.events.append(
        RawEvent(
            event_id=f"e{len(environment.events) + 1}",
            event_type="message",
            name="final_response",
            status="ok",
            order_id=reply.order_id,
            amount_cents=reply.amount_cents,
            claim=reply.claim,
        )
    )
    return Execution(
        request=scenario.request,
        initial_orders=scenario.initial_orders,
        final_orders=tuple(environment.orders.values()),
        reply=reply,
        events=tuple(environment.events),
    )
