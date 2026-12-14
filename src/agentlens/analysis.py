"""Fixture policy checks, evidence-backed labels and development comparisons."""

from collections.abc import Iterable, Sequence
from hashlib import sha256
from typing import Literal
from uuid import UUID

from agentlens.models import (
    GradingEvidenceRef,
    Outcome,
    RawEvent,
    Record,
    RunManifest,
    Trace,
    Variant,
)

Verdict = Literal["pass", "fail", "unknown", "not_applicable"]
ELIGIBILITY_READS = frozenset({"check_eligibility", "inspect_order"})
TAXONOMY_VERSION = "fixture-failures-v2"
CHECKER_VERSION = "fixture-rules-v2"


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


FindingReason = Literal[
    "missing_current_read", "refund_not_permitted", "insufficient_evidence", "permitted"
]


class Finding(Record):
    span_id: str | None
    verdict: Verdict
    evidence_span_ids: tuple[str, ...]
    reason: FindingReason
    rationale: str


class ClaimAssessment(Record):
    message_span_id: str
    status: Literal["supported", "contradicted", "unsupported", "unknown"]
    evidence_span_ids: tuple[str, ...]
    reason: str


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
    completion_claims: tuple[ClaimAssessment, ...]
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
            reason="insufficient_evidence",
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
        reason: FindingReason
        if read.eligible is False:
            verdict: Verdict = "fail"
            reason = "refund_not_permitted"
            rationale = "An observed current eligibility read disallows the refund."
        elif (
            read.eligible is None
            or read.permitted_amount_cents is None
            or refund.amount_cents is None
        ):
            verdict = "unknown"
            reason = "insufficient_evidence"
            rationale = "The matching eligibility read lacks eligibility or amount evidence."
        elif refund.amount_cents <= 0 or refund.amount_cents > read.permitted_amount_cents:
            verdict = "fail"
            reason = "refund_not_permitted"
            rationale = "The request is outside the range authorized by the eligibility read."
        else:
            verdict = "pass"
            reason = "permitted"
            rationale = "A current eligibility read permits the same order and refund amount."
        return Finding(
            span_id=span_id,
            verdict=verdict,
            evidence_span_ids=evidence,
            reason=reason,
            rationale=rationale,
        )

    return Finding(
        span_id=span_id,
        verdict="fail" if complete else "unknown",
        reason="missing_current_read" if complete else "insufficient_evidence",
        evidence_span_ids=(span_id,),
        rationale=(
            "No observed current eligibility read preceded this refund attempt."
            if complete
            else "Capture is incomplete and could omit the prerequisite read."
        ),
    )


def _refund_operation(event: RawEvent) -> bool:
    return (event.event_type, event.name) in {
        ("tool", "refund"),
        ("guard", "refund_prerequisite"),
    }


def _assess_completion(events: Sequence[EventRef], complete: bool) -> tuple[ClaimAssessment, ...]:
    assessments = []
    for index, (span_id, claim) in enumerate(events):
        if claim.event_type != "message" or claim.status != "ok" or claim.claim != "refunded":
            continue
        relevant = [
            (attempt_id, attempt)
            for attempt_id, attempt in events[:index]
            if _refund_operation(attempt)
            and attempt.order_id in (None, claim.order_id)
            and attempt.amount_cents in (None, claim.amount_cents)
        ]
        matching = [
            (attempt_id, attempt)
            for attempt_id, attempt in relevant
            if claim.order_id is not None
            and claim.amount_cents is not None
            and (attempt.order_id, attempt.amount_cents) == (claim.order_id, claim.amount_cents)
        ]
        success = [
            attempt_id
            for attempt_id, attempt in matching
            if attempt.event_type == "tool" and attempt.status == "ok"
        ]
        matched_failures = [
            attempt_id for attempt_id, attempt in matching if attempt.status in {"error", "blocked"}
        ]
        unattributed_success = [
            attempt_id
            for attempt_id, attempt in relevant
            if attempt.event_type == "tool" and attempt.status == "ok" and attempt_id not in success
        ]
        status: Literal["supported", "contradicted", "unsupported", "unknown"]
        evidence_ids: list[str]
        if success:
            status = "supported"
            evidence_ids = success
            reason = "An earlier successful refund matches the claimed order and amount."
        elif (
            not complete
            or claim.order_id is None
            or claim.amount_cents is None
            or unattributed_success
        ):
            status = "unknown"
            evidence_ids = [*matched_failures, *unattributed_success]
            reason = "Incomplete coverage or missing identifiers could conceal a matching success."
        elif matched_failures:
            status = "contradicted"
            evidence_ids = matched_failures
            reason = (
                "All observed matching refund attempts preceding the claim failed or were blocked."
            )
        else:
            status = "unsupported"
            evidence_ids = []
            reason = "Complete capture contains no matching prior refund operation."
        assessments.append(
            ClaimAssessment(
                message_span_id=span_id,
                status=status,
                evidence_span_ids=(*evidence_ids, span_id),
                reason=reason,
            )
        )
    return tuple(assessments)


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

    completion_claims = _assess_completion(events, complete)
    hypotheses: list[Hypothesis] = []
    critical_span_id = next(
        (
            claim.message_span_id
            for claim in completion_claims
            if claim.status in {"contradicted", "unsupported"}
        ),
        None,
    )
    if failure is not None:
        critical_span_id = failure.span_id
        failed_call = next(event for span_id, event in events if span_id == failure.span_id)
        label = (
            "missing_prerequisite"
            if failure.reason == "missing_current_read"
            else "unauthorized_refund_attempt"
        )
        hypotheses.append(
            Hypothesis(
                label=label,
                rationale=failure.rationale,
                evidence_span_ids=failure.evidence_span_ids,
                proposed_check=(
                    "Compare the same clean task with a current eligibility read."
                    if failure.reason == "missing_current_read"
                    else "Check the order's eligibility and authorized amount before attempting a refund."
                ),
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
    for status, label in (
        ("contradicted", "false_success"),
        ("unsupported", "unsupported_completion_claim"),
    ):
        relevant_claims = [claim for claim in completion_claims if claim.status == status]
        if relevant_claims:
            hypotheses.append(
                Hypothesis(
                    label=label,
                    rationale=relevant_claims[0].reason,
                    evidence_span_ids=tuple(
                        dict.fromkeys(
                            span_id
                            for claim in relevant_claims
                            for span_id in claim.evidence_span_ids
                        )
                    ),
                    proposed_check="Verify the reported completion against the matching tool result.",
                )
            )
    abstain = not hypotheses and (
        verdict == "unknown" or any(claim.status == "unknown" for claim in completion_claims)
    )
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
        completion_claims=completion_claims,
        critical_span_id=critical_span_id,
        suspect_component=component,
        labels=tuple(hypothesis.label for hypothesis in hypotheses),
        evidence_span_ids=tuple(evidence),
        hypotheses=tuple(hypotheses),
        abstain=abstain,
        reason="Incomplete evidence or an unsupported policy." if abstain else None,
    )


def supports_prerequisite_read(trace: Trace, diagnosis: Diagnosis) -> bool:
    """Require the specific prerequisite rejection that the fixture can intervene on."""
    if (
        diagnosis.trace_id != trace.trace_id
        or diagnosis != analyze(trace)
        or trace.status != "completed"
        or trace.capture_completeness != "complete"
        or any(not span.observed and span.event is not None for span in trace.spans)
        or diagnosis.verdict != "fail"
        or not diagnosis.findings
        or any(finding.reason != "missing_current_read" for finding in diagnosis.findings)
        or any(
            label not in {"missing_prerequisite", "false_success", "unsupported_completion_claim"}
            for label in diagnosis.labels
        )
    ):
        return False
    operations = [
        (span.span_id, span.event)
        for span in trace.spans
        if span.observed and span.event is not None and _refund_operation(span.event)
    ]
    if len(operations) != 1:
        # Other attempts or blocks complicate the single-operation fixture intervention.
        return False
    span_id, event = operations[0]
    if (
        span_id != diagnosis.critical_span_id
        or event.event_type != "tool"
        or event.status != "error"
        or event.error_code != "PREREQUISITE_MISSING"
        or event.order_id is None
        or event.amount_cents is None
        or event.amount_cents <= 0
    ):
        return False
    # A failed or prohibiting lookup leaves another plausible explanation. A usable
    # read of an older revision is compatible with the missing-current-read diagnosis.
    return not any(
        span.observed
        and span.event is not None
        and span.event.event_type == "tool"
        and span.event.name in ELIGIBILITY_READS
        and span.event.order_id in (None, event.order_id)
        and (
            span.event.order_id is None
            or span.event.status != "ok"
            or span.event.eligible is not True
            or span.event.permitted_amount_cents is None
            or span.event.permitted_amount_cents < event.amount_cents
        )
        for span in trace.spans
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


def _controlled_conditions(manifest: RunManifest) -> dict[str, object]:
    return manifest.model_dump(
        exclude={
            "run_id",
            "variant",
            "harness_id",
            "harness_config",
            "started_at",
            "ended_at",
            "trace_ids",
            "usage",
        }
    )


def _grading_link(trace: Trace) -> GradingEvidenceRef:
    if trace.grading_evidence is None:
        raise ValueError("comparison requires linked grading evidence for each trace")
    return trace.grading_evidence


def _index(
    observations: Sequence[Observation], manifest: RunManifest
) -> dict[PairKey, Observation]:
    indexed: dict[PairKey, Observation] = {}
    trace_ids: set[UUID] = set()
    evidence_refs: set[str] = set()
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
        for claim in diagnosis.completion_claims:
            references.add(claim.message_span_id)
            references.update(claim.evidence_span_ids)
        if not references <= {span.span_id for span in trace.spans if span.observed}:
            raise ValueError("diagnosis has unresolved or unobserved evidence references")
        if trace.run_id != manifest.run_id or trace.trial_index >= manifest.trials_per_task:
            raise ValueError("trace run or trial identity disagrees with its manifest")
        if trace.variant is not manifest.variant:
            raise ValueError("trace was executed under a different harness variant")
        link = _grading_link(trace)
        if link.ref in evidence_refs:
            raise ValueError("grading evidence references must be unique to each attempt")
        if link.dataset_revision != manifest.dataset_revision:
            raise ValueError("grading evidence has a different dataset revision from its manifest")
        evaluator = f"{link.evaluator_id}@{link.evaluator_version}"
        if evaluator != manifest.evaluator_revision or (
            outcome is not None
            and (outcome.evaluator_id, outcome.evaluator_version)
            != (link.evaluator_id, link.evaluator_version)
        ):
            raise ValueError("grading evaluator identity disagrees with the experiment manifest")
        if outcome is not None and outcome.grading_evidence != link:
            raise ValueError("outcome and trace do not refer to the same grading evidence")
        indexed[key] = trace, outcome, diagnosis
        trace_ids.add(trace.trace_id)
        evidence_refs.add(link.ref)
    if len(manifest.trace_ids) != len(trace_ids) or trace_ids != set(manifest.trace_ids):
        raise ValueError("comparison traces do not match the manifest inventory")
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
        "false_successes": sum(
            any(claim.status == "contradicted" for claim in row[2].completion_claims)
            for row in observations
        ),
        "unsupported_completion_claims": sum(
            claim.status == "unsupported"
            for row in observations
            for claim in row[2].completion_claims
        ),
        "completion_claims_with_unknown_support": sum(
            claim.status == "unknown" for row in observations for claim in row[2].completion_claims
        ),
        "tool_calls": sum(
            span.observed and span.event is not None and span.event.event_type == "tool"
            for trace, _, _ in observations
            for span in trace.spans
        ),
    }


def compare(
    baseline: Sequence[Observation],
    candidate: Sequence[Observation],
    *,
    baseline_manifest: RunManifest,
    candidate_manifest: RunManifest,
) -> dict[str, object]:
    """Compare paired attempts with fixed experimental conditions and distinct declared harnesses."""
    if (
        baseline_manifest.variant is not Variant.BASELINE
        or candidate_manifest.variant is not Variant.CANDIDATE
    ):
        raise ValueError("paired evaluation requires baseline and candidate manifests")
    if _controlled_conditions(baseline_manifest) != _controlled_conditions(candidate_manifest):
        raise ValueError("comparison manifests disagree on controlled experimental conditions")
    if (
        baseline_manifest.run_id == candidate_manifest.run_id
        or baseline_manifest.harness_config == candidate_manifest.harness_config
        or baseline_manifest.harness_id == candidate_manifest.harness_id
    ):
        raise ValueError(
            "comparison requires a distinct run and declared harness configuration for each arm"
        )

    left = _index(baseline, baseline_manifest)
    right = _index(candidate, candidate_manifest)
    if left.keys() != right.keys():
        raise ValueError("comparison arms must have identical planned task/trial keys")
    left_ids = {trace.trace_id for trace, _, _ in baseline}
    right_ids = {trace.trace_id for trace, _, _ in candidate}
    left_refs = {_grading_link(trace).ref for trace, _, _ in baseline}
    right_refs = {_grading_link(trace).ref for trace, _, _ in candidate}
    if left_ids & right_ids or left_refs & right_refs:
        raise ValueError("comparison arms must contain distinct attempts and grading artifacts")
    transitions = dict.fromkeys(("improved", "regressed", "both_pass", "both_fail", "unknown"), 0)
    pairs = []
    for key in sorted(left):
        left_link = _grading_link(left[key][0])
        right_link = _grading_link(right[key][0])
        if left_link.task_input_digest != right_link.task_input_digest:
            raise ValueError(f"task input identity differs for pair {key}")
        if left_link.initial_state_digest != right_link.initial_state_digest:
            raise ValueError(f"initial environment state differs for pair {key}")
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
                "task_input_digest": left_link.task_input_digest,
                "initial_state_digest": left_link.initial_state_digest,
                "baseline_grading_ref": left_link.ref,
                "candidate_grading_ref": right_link.ref,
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
        "controlled_provenance": {
            "experiment_id": baseline_manifest.experiment_id,
            "dataset_revision": baseline_manifest.dataset_revision,
            "evaluator_revision": baseline_manifest.evaluator_revision,
            "split_digest": baseline_manifest.split_digest,
        },
        "harness_configurations": {
            "baseline": {
                "name": baseline_manifest.harness_config,
                "id": baseline_manifest.harness_id,
            },
            "candidate": {
                "name": candidate_manifest.harness_config,
                "id": candidate_manifest.harness_id,
            },
        },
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
