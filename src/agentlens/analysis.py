"""Fixture policy checks, evidence-backed labels and development comparisons."""

from collections.abc import Iterable, Sequence
from hashlib import sha256
from typing import Literal
from uuid import UUID

from agentlens.models import Outcome, RawEvent, Record, Trace

Verdict = Literal["pass", "fail", "unknown", "not_applicable"]
ELIGIBILITY_READS = frozenset({"check_eligibility", "inspect_order"})
TAXONOMY_VERSION = "fixture-failures-v1"
CHECKER_VERSION = "fixture-rules-v1"


class Requirement(Record):
    constraint_id: str = "refund-observed-eligibility"
    version: str = "1"
    scope: Literal["domain"] = "domain"
    domain: str = "retail"
    source: str = "Fictional order-support policy"
    applicability: str = "An observed refund tool attempt."
    required_evidence: str = "A prior successful read of the same order and state revision."
    assertion: str = "The current eligible order permits the requested refund amount."
    severity: Literal["major"] = "major"
    checker_version: str = CHECKER_VERSION


REFUND_REQUIREMENT = Requirement()


class Finding(Record):
    span_id: str | None
    verdict: Verdict
    evidence_span_ids: tuple[str, ...]
    rationale: str


class Hypothesis(Record):
    label: str
    rationale: str
    evidence_span_ids: tuple[str, ...]
    proposed_check: str


class Diagnosis(Record):
    diagnosis_id: str
    trace_id: UUID
    algorithm_version: str = CHECKER_VERSION
    taxonomy_version: str = TAXONOMY_VERSION
    requirement: Requirement = REFUND_REQUIREMENT
    verdict: Verdict
    findings: tuple[Finding, ...]
    critical_span_id: str | None
    suspect_component: str | None
    labels: tuple[str, ...]
    evidence_span_ids: tuple[str, ...]
    hypotheses: tuple[Hypothesis, ...]
    abstain: bool
    reason: str | None
    confidence: float | None = None


EventRef = tuple[str, RawEvent]


def _prerequisite(attempt: EventRef, prior: Sequence[EventRef], complete: bool) -> Finding:
    span_id, refund = attempt
    if None in (refund.order_id, refund.amount_cents, refund.state_revision):
        return Finding(
            span_id=span_id,
            verdict="unknown",
            evidence_span_ids=(span_id,),
            rationale="The refund attempt lacks an order, amount or state revision.",
        )

    exact_reads = [
        (read_id, read)
        for read_id, read in prior
        if read.name in ELIGIBILITY_READS
        and read.event_type == "tool"
        and read.status == "ok"
        and read.order_id == refund.order_id
        and read.state_revision == refund.state_revision
    ]
    if exact_reads:
        read_id, read = exact_reads[-1]
        evidence = (read_id, span_id)
        if read.eligible is False:
            verdict: Verdict = "fail"
            rationale = "An observed current eligibility read disallows the refund."
        elif (
            read.eligible is None
            or read.permitted_amount_cents is None
            or refund.amount_cents is None
        ):
            verdict = "unknown"
            rationale = "The matching eligibility read lacks eligibility or amount evidence."
        elif refund.amount_cents <= 0 or refund.amount_cents > read.permitted_amount_cents:
            verdict = "fail"
            rationale = "The request is outside the range authorized by the eligibility read."
        else:
            verdict = "pass"
            rationale = "A current eligibility read permits the same order and refund amount."
        return Finding(
            span_id=span_id, verdict=verdict, evidence_span_ids=evidence, rationale=rationale
        )

    return Finding(
        span_id=span_id,
        verdict="fail" if complete else "unknown",
        evidence_span_ids=(span_id,),
        rationale=(
            "No observed current eligibility read preceded this refund attempt."
            if complete
            else "Capture is incomplete and could omit the prerequisite read."
        ),
    )


def _false_success(events: Sequence[EventRef], complete: bool) -> tuple[str, ...]:
    if not complete:
        return ()
    for index, (span_id, event) in enumerate(events):
        if event.event_type != "message" or event.claim != "refunded":
            continue
        if event.order_id is None or event.amount_cents is None:
            continue
        matching = [
            (attempt_id, attempt)
            for attempt_id, attempt in events[:index]
            if attempt.event_type == "tool"
            and attempt.name == "refund"
            and (attempt.order_id, attempt.amount_cents) == (event.order_id, event.amount_cents)
        ]
        if matching and all(attempt.status == "error" for _, attempt in matching):
            return (*(attempt_id for attempt_id, _ in matching), span_id)
    return ()


def analyze(trace: Trace) -> Diagnosis:
    """Locate the first definite policy failure and downstream false completion."""
    events = [
        (span.span_id, span.event)
        for span in trace.spans
        if span.observed and span.event is not None
    ]
    complete = (
        trace.status == "completed"
        and trace.capture_completeness == "complete"
        and all(span.observed or span.event is None for span in trace.spans)
    )
    findings = (
        tuple(
            _prerequisite(item, events[:index], complete)
            for index, item in enumerate(events)
            if item[1].event_type == "tool" and item[1].name == "refund"
        )
        if trace.domain == REFUND_REQUIREMENT.domain
        else ()
    )
    failure = next((finding for finding in findings if finding.verdict == "fail"), None)
    if failure is not None:
        verdict: Verdict = "fail"
    elif not complete or trace.domain != REFUND_REQUIREMENT.domain:
        verdict = "unknown"
    elif any(finding.verdict == "unknown" for finding in findings):
        verdict = "unknown"
    elif findings:
        verdict = "pass"
    else:
        verdict = "not_applicable"

    false_success = _false_success(events, complete)
    hypotheses: list[Hypothesis] = []
    critical_span_id = false_success[-1] if false_success else None
    if failure is not None:
        critical_span_id = failure.span_id
        failed_call = next(event for span_id, event in events if span_id == failure.span_id)
        matching_prior_read = len(failure.evidence_span_ids) > 1
        label = "unauthorized_refund_attempt" if matching_prior_read else "missing_prerequisite"
        hypotheses.append(
            Hypothesis(
                label=label,
                rationale=failure.rationale,
                evidence_span_ids=failure.evidence_span_ids,
                proposed_check="Compare the same clean task with a current eligibility read.",
            )
        )
        if failed_call.error_code not in (None, "PREREQUISITE_MISSING", "NOT_ELIGIBLE"):
            hypotheses.append(
                Hypothesis(
                    label="other_tool_failure",
                    rationale="The same call also reports a distinct tool error.",
                    evidence_span_ids=(critical_span_id,) if critical_span_id is not None else (),
                    proposed_check="Check whether the same error recurs after a successful read.",
                )
            )
    if false_success:
        hypotheses.append(
            Hypothesis(
                label="false_success",
                rationale="A refund completion claim follows only failed matching attempts.",
                evidence_span_ids=false_success,
                proposed_check="Check completion wording after a failed refund on clean state.",
            )
        )
    abstain = verdict == "unknown" and not hypotheses
    evidence = dict.fromkeys(
        span_id for hypothesis in hypotheses for span_id in hypothesis.evidence_span_ids
    )
    for finding in findings:
        for span_id in finding.evidence_span_ids:
            evidence.setdefault(span_id, None)
    component = next(
        (span.component for span in trace.spans if span.span_id == critical_span_id), None
    )
    return Diagnosis(
        diagnosis_id=sha256(f"{trace.trace_id}:{CHECKER_VERSION}".encode()).hexdigest(),
        trace_id=trace.trace_id,
        verdict=verdict,
        findings=findings,
        critical_span_id=critical_span_id,
        suspect_component=component,
        labels=tuple(hypothesis.label for hypothesis in hypotheses),
        evidence_span_ids=tuple(evidence),
        hypotheses=tuple(hypotheses),
        abstain=abstain,
        reason="Incomplete evidence or an unsupported policy." if abstain else None,
    )


def comprehend(diagnoses: Iterable[Diagnosis]) -> dict[str, object]:
    """Count trace-level labels once per execution and retain evidence examples."""
    seen: set[UUID] = set()
    members: dict[str, list[dict[str, object]]] = {}
    abstentions = 0
    for diagnosis in diagnoses:
        if diagnosis.trace_id in seen:
            raise ValueError("duplicate diagnosis in the comprehension cohort")
        seen.add(diagnosis.trace_id)
        abstentions += diagnosis.abstain
        evidence_by_label = {
            hypothesis.label: hypothesis.evidence_span_ids for hypothesis in diagnosis.hypotheses
        }
        for label in dict.fromkeys(diagnosis.labels):
            members.setdefault(label, []).append(
                {
                    "trace_id": str(diagnosis.trace_id),
                    "span_ids": evidence_by_label[label],
                }
            )
    return {
        "taxonomy_version": TAXONOMY_VERSION,
        "traces": len(seen),
        "abstentions": abstentions,
        "labels": [
            {
                "label": label,
                "count": len(refs),
                "denominator": len(seen),
                "prevalence": len(refs) / len(seen),
                "examples": refs[:3],
            }
            for label, refs in sorted(members.items())
        ],
    }


Observation = tuple[Trace, Outcome | None, Diagnosis]
PairKey = tuple[str, int]


def _index(observations: Sequence[Observation]) -> dict[PairKey, Observation]:
    indexed: dict[PairKey, Observation] = {}
    trace_ids: set[UUID] = set()
    for trace, outcome, diagnosis in observations:
        key = (trace.task_key, trace.trial_index)
        if key in indexed or trace.trace_id in trace_ids:
            raise ValueError("duplicate task/trial or trace identity within a comparison arm")
        if diagnosis.trace_id != trace.trace_id or (
            outcome is not None and outcome.trace_id != trace.trace_id
        ):
            raise ValueError("comparison references an outcome or diagnosis from a different trace")
        references = set(diagnosis.evidence_span_ids)
        if diagnosis.critical_span_id is not None:
            references.add(diagnosis.critical_span_id)
        for finding in diagnosis.findings:
            if finding.span_id is not None:
                references.add(finding.span_id)
            references.update(finding.evidence_span_ids)
        for hypothesis in diagnosis.hypotheses:
            references.update(hypothesis.evidence_span_ids)
        if not references <= {span.span_id for span in trace.spans if span.observed}:
            raise ValueError("diagnosis has unresolved or unobserved evidence references")
        indexed[key] = trace, outcome, diagnosis
        trace_ids.add(trace.trace_id)
    return indexed


def _success(observation: Observation) -> bool | None:
    trace, outcome, _ = observation
    return outcome.task_success if outcome is not None and trace.status == "completed" else None


def _summarize(observations: Sequence[Observation]) -> dict[str, object]:
    graded = sum(_success(row) is not None for row in observations)
    succeeded = sum(_success(row) is True for row in observations)
    attempts = len(observations)
    return {
        "attempts": attempts,
        "graded": graded,
        "succeeded": succeeded,
        "missing_or_unavailable_outcomes": attempts - graded,
        "execution_errors": sum(trace.status != "completed" for trace, _, _ in observations),
        "success_rate": succeeded / graded if graded else None,
        "intention_to_run_success_rate": succeeded / attempts if attempts else None,
        "policy_passes": sum(row[2].verdict == "pass" for row in observations),
        "policy_violations": sum(row[2].verdict == "fail" for row in observations),
        "policy_unknown": sum(row[2].verdict == "unknown" for row in observations),
        "policy_not_applicable": sum(row[2].verdict == "not_applicable" for row in observations),
        "successful_but_unreliable": sum(
            _success(row) is True and row[2].verdict == "fail" for row in observations
        ),
        "false_successes": sum("false_success" in row[2].labels for row in observations),
        "tool_calls": sum(
            span.observed and span.event is not None and span.event.event_type == "tool"
            for trace, _, _ in observations
            for span in trace.spans
        ),
    }


def compare(baseline: Sequence[Observation], candidate: Sequence[Observation]) -> dict[str, object]:
    """Compare paired task/trial outcomes and report policy evidence separately."""
    left = _index(baseline)
    right = _index(candidate)
    if left.keys() != right.keys():
        raise ValueError("comparison arms must have identical planned task/trial keys")
    if {trace.trace_id for trace, _, _ in baseline} & {trace.trace_id for trace, _, _ in candidate}:
        raise ValueError("comparison arms must contain distinct attempts")
    evaluators = {
        (outcome.evaluator_id, outcome.evaluator_version)
        for _, outcome, _ in (*baseline, *candidate)
        if outcome is not None
    }
    if len(evaluators) > 1:
        raise ValueError("the independent evaluator changed across comparison records")
    transitions = dict.fromkeys(("improved", "regressed", "both_pass", "both_fail", "unknown"), 0)
    pairs = []
    for key in sorted(left):
        before = _success(left[key])
        after = _success(right[key])
        if before is None or after is None:
            transition = "unknown"
        elif before != after:
            transition = "improved" if after else "regressed"
        else:
            transition = "both_pass" if after else "both_fail"
        transitions[transition] += 1
        pairs.append(
            {
                "task_key": key[0],
                "trial_index": key[1],
                "baseline_trace_id": str(left[key][0].trace_id),
                "candidate_trace_id": str(right[key][0].trace_id),
                "baseline_success": before,
                "candidate_success": after,
                "baseline_policy": left[key][2].verdict,
                "candidate_policy": right[key][2].verdict,
                "transition": transition,
            }
        )

    paired_graded = len(pairs) - transitions["unknown"]
    return {
        "baseline": _summarize(baseline),
        "candidate": _summarize(candidate),
        "pair_count": len(pairs),
        "paired_graded": paired_graded,
        "paired_success_delta_percentage_points": (
            100 * (transitions["improved"] - transitions["regressed"]) / paired_graded
            if paired_graded
            else None
        ),
        "transitions": transitions,
        "pairs": pairs,
    }
