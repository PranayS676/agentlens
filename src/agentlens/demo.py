"""Run and persist the synthetic order-support experiment."""

import subprocess
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from .analysis import (
    Diagnosis,
    analyze,
    compare,
    comprehend,
    supports_prerequisite_read,
)
from .artifacts import ArtifactStore, canonical_json, content_digest
from .fixture import TASKS, Scenario, execute
from .grader import capture_evidence, evidence_link, grade_evidence, regrade
from .models import (
    Outcome,
    RawTrace,
    RunManifest,
    Trace,
    Usage,
    Variant,
    normalize,
    utc_now,
)

EXECUTION_CONFIG = {
    Variant.BASELINE: "original-script",
    Variant.RETRY: "original-script",
    Variant.TARGETED: "fixture-only-prerequisite-read",
    Variant.CANDIDATE: "configured-prerequisite-guard",
}
LIMITATIONS = (
    "Synthetic development cases exercise the pipeline.",
    "The targeted arm adds an eligibility read and may use more tool calls.",
    "Fixture traces provide no statistical, matched-compute, or transfer evidence.",
)


@dataclass(frozen=True)
class Attempt:
    trace_ref: str
    outcome_ref: str
    diagnosis_ref: str
    side_effects: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class Run:
    manifest: RunManifest
    manifest_ref: str
    attempts: dict[str, Attempt]


def _git_metadata(package: Path) -> tuple[str | None, bool | None, str | None]:
    """Read local build provenance when running directly from a checkout."""
    root = package.parent.parent
    lock = root / "uv.lock"
    lock_digest = (
        sha256(lock.read_text(encoding="utf-8").encode()).hexdigest() if lock.is_file() else None
    )
    if not (root / ".git").exists():
        return None, None, lock_digest
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None, None, lock_digest
    return head, bool(status), lock_digest


class Demo:
    def __init__(self, store: ArtifactStore) -> None:
        self.store = store
        self.checksums: dict[str, str] = {}
        package = Path(__file__).parent
        self.code_sha, self.dirty_tree, self.lock_digest = _git_metadata(package)
        self.source_digest = content_digest(
            {path.name: path.read_text(encoding="utf-8") for path in sorted(package.glob("*.py"))}
        )
        tasks = tuple(scenario.task for scenario in TASKS)
        self.split_digest = content_digest([task.model_dump(mode="json") for task in tasks])
        self.prompt_digest = content_digest(
            {"fixture_script_version": "1", "source": self.source_digest}
        )
        self.tool_digest = content_digest(
            {"fixture_tool_version": "1", "source": self.source_digest}
        )
        self.policy_digest = content_digest(
            {"fixture_policy_version": "1", "source": self.source_digest}
        )
        protocol = {
            "schema_version": "1.0",
            "fixture": True,
            "source_digest": self.source_digest,
            "arms": dict(EXECUTION_CONFIG),
            "split_digest": self.split_digest,
            "task_conditions": {
                scenario.task.task_key: {
                    "task_input_digest": content_digest(asdict(scenario.request)),
                    "initial_state_digest": scenario.initial_state_digest,
                    "dataset_revision": scenario.task.revision,
                }
                for scenario in TASKS
            },
            "trials_per_task": 1,
            "recovery_selection": "first independently failed baseline with a supported prerequisite-read intervention",
            "evaluator_revision": "fixture-state-and-message@1",
            "limitations": LIMITATIONS,
        }
        self.experiment_id = content_digest(protocol)
        self.write("protocol.json", {**protocol, "experiment_id": self.experiment_id})
        self.write(
            "split_manifest.json",
            {"schema_version": "1.0", "tasks": [task.model_dump(mode="json") for task in tasks]},
        )
        for scenario in TASKS:
            self.write(scenario.task.public_input_ref, asdict(scenario.request))

    def write(self, ref: str, record: object) -> None:
        self.checksums[ref] = self.store.write_json(ref, record)

    def run(
        self, variant: Variant, tasks: tuple[Scenario, ...], parent: Attempt | None = None
    ) -> Run:
        start = utc_now()
        run_id = uuid4()
        run_dir = f"runs/{run_id}"
        attempts: dict[str, Attempt] = {}
        trace_ids = []
        total_calls = 0
        parent_trace = self.load_trace(parent) if parent else None
        for task in tasks:
            if parent_trace is not None:
                parent_link = parent_trace.grading_evidence
                if (
                    parent_link is None
                    or parent_trace.task_key != task.task.task_key
                    or parent_link.task_input_digest != content_digest(asdict(task.request))
                    or parent_link.initial_state_digest != task.initial_state_digest
                ):
                    raise ValueError("recovery must use the original task input and initial state")
            trace_id = uuid4()
            started_at = utc_now()
            execution = execute(task, variant)
            ended_at = utc_now()
            evidence = capture_evidence(execution, task.task, trace_id)
            link = evidence_link(evidence, f"{run_dir}/grading/{trace_id}.json")
            self.write(link.ref, evidence)
            raw_ref = f"{run_dir}/raw/{trace_id}.json"
            raw = RawTrace(
                task=task.task,
                trace_id=trace_id,
                run_id=run_id,
                variant=variant,
                events=execution.events,
                initial_state_digest=task.initial_state_digest,
                final_state_digest=content_digest(
                    [asdict(order) for order in execution.final_orders]
                ),
                parent_trace_id=parent_trace.trace_id if parent_trace else None,
                started_at=started_at,
                ended_at=ended_at,
            )
            self.write(raw_ref, raw)
            trace = normalize(raw, raw_ref, link)
            trace_ref = f"{run_dir}/normalized/{trace_id}.json"
            outcome_ref = f"{run_dir}/outcomes/{trace_id}.json"
            diagnosis_ref = f"analysis/diagnoses/{trace_id}.json"
            self.write(trace_ref, trace)
            self.write(outcome_ref, grade_evidence(evidence, link))
            self.write(diagnosis_ref, analyze(trace))
            effects: tuple[dict[str, object], ...] = tuple(
                {"before": asdict(before), "after": asdict(after)}
                for before, after in zip(
                    execution.initial_orders, execution.final_orders, strict=True
                )
                if before != after
            )
            attempts[task.task.task_key] = Attempt(trace_ref, outcome_ref, diagnosis_ref, effects)
            trace_ids.append(trace_id)
            total_calls += sum(event.event_type == "tool" for event in raw.events)
        manifest = RunManifest(
            experiment_id=self.experiment_id,
            run_id=run_id,
            variant=variant,
            harness_config=EXECUTION_CONFIG[variant],
            harness_id=content_digest(
                {
                    "source": self.source_digest,
                    "config": EXECUTION_CONFIG[variant],
                    "prompt": self.prompt_digest,
                    "tool": self.tool_digest,
                    "policy": self.policy_digest,
                }
            ),
            code_sha=self.code_sha,
            dirty_tree=self.dirty_tree,
            source_digest=self.source_digest,
            dependency_lock_digest=self.lock_digest,
            split_digest=self.split_digest,
            prompt_digest=self.prompt_digest,
            tool_digest=self.tool_digest,
            policy_digest=self.policy_digest,
            started_at=start,
            ended_at=utc_now(),
            status="completed",
            trace_ids=tuple(trace_ids),
            usage=Usage(tool_calls=total_calls, model_requests=0),
        )
        manifest_ref = f"{run_dir}/manifest.json"
        self.write(manifest_ref, manifest)
        return Run(manifest, manifest_ref, attempts)

    def load_trace(self, attempt: Attempt) -> Trace:
        return Trace.model_validate_json(canonical_json(self.store.read_json(attempt.trace_ref)))

    def load(self, attempt: Attempt) -> tuple[Trace, Outcome, Diagnosis]:
        trace = self.load_trace(attempt)
        outcome = Outcome.model_validate_json(
            canonical_json(self.store.read_json(attempt.outcome_ref))
        )
        diagnosis = Diagnosis.model_validate_json(
            canonical_json(self.store.read_json(attempt.diagnosis_ref))
        )
        return trace, regrade(self.store, trace, outcome), diagnosis

    def recover(self, baseline: Run) -> tuple[str, Run, Run]:
        for task in TASKS:
            origin = baseline.attempts[task.task.task_key]
            old_trace, old_outcome, diagnosis = self.load(origin)
            if _matches_recovery_request(task, old_trace, old_outcome, diagnosis):
                break
        else:
            raise ValueError("no failed prerequisite case for fixture recovery")

        intervention = {
            "schema_version": "1.0",
            "diagnosis_ref": origin.diagnosis_ref,
            "critical_span_id": diagnosis.critical_span_id,
            "type": "prerequisite_read",
            "changed_fields": {"before_refund": "read current eligibility for the requested order"},
            "expected_effect": "allow a legitimate simulated refund and truthful confirmation",
            "allowed_scope": "single clean execution in the fictional simulator",
        }
        intervention_id = content_digest(intervention)
        intervention_ref = f"analysis/interventions/{intervention_id}.json"
        self.write(intervention_ref, {**intervention, "intervention_id": intervention_id})
        retry = self.run(Variant.RETRY, (task,), origin)
        targeted = self.run(Variant.TARGETED, (task,), origin)
        if retry.manifest.harness_id != baseline.manifest.harness_id:
            raise ValueError("unmodified retry used a different harness")

        def describe(attempt: Attempt) -> dict[str, object]:
            trace, outcome, report = self.load(attempt)
            link = trace.grading_evidence
            if link is None:
                raise ValueError("recovery attempt is missing grading evidence")
            return {
                "trace_id": str(trace.trace_id),
                "trace_ref": attempt.trace_ref,
                "initial_state_digest": link.initial_state_digest,
                "grading_evidence_ref": link.ref,
                "outcome_ref": attempt.outcome_ref,
                "task_success": outcome.task_success,
                "constraint_verdict": report.verdict,
                "tool_calls": sum(span.tool_call_id is not None for span in trace.spans),
                "simulated_state_changes": attempt.side_effects,
            }

        control = describe(retry.attempts[task.task.task_key])
        treated = describe(targeted.attempts[task.task.task_key])
        supports = (
            control["task_success"] is False
            and treated["task_success"] is True
            and treated["constraint_verdict"] == "pass"
        )
        recovery_ref = f"analysis/recoveries/{old_trace.trace_id}.json"
        self.write(
            recovery_ref,
            {
                "schema_version": "1.0",
                "recovery_id": str(old_trace.trace_id),
                "intervention_ref": intervention_ref,
                "baseline": describe(origin),
                "control": control,
                "targeted": treated,
                "fidelity_mode": "fresh_run",
                "prefix_match": None,
                "status": "supports_fixture_mechanism" if supports else "inconclusive",
                "confounders": LIMITATIONS[1:],
            },
        )
        return recovery_ref, retry, targeted


def _matches_recovery_request(
    task: Scenario, trace: Trace, outcome: Outcome, diagnosis: Diagnosis
) -> bool:
    request = task.request
    if (
        outcome.task_success is not False
        or request.route != "direct"
        or not supports_prerequisite_read(trace, diagnosis)
    ):
        return False
    return any(
        span.span_id == diagnosis.critical_span_id
        and span.event is not None
        and (span.event.order_id, span.event.amount_cents)
        == (request.order_id, request.amount_cents)
        for span in trace.spans
    )


def run_demo(output: Path) -> Path:
    """Put each invocation in a new directory so previous evidence stays intact."""
    root = output / f"fixture-{uuid4()}"
    root.mkdir(parents=True)
    demo = Demo(ArtifactStore(root))
    baseline = demo.run(Variant.BASELINE, TASKS)
    recovery_ref, retry, targeted = demo.recover(baseline)
    candidate = demo.run(Variant.CANDIDATE, TASKS)

    baseline_rows = [demo.load(attempt) for attempt in baseline.attempts.values()]
    candidate_rows = [demo.load(attempt) for attempt in candidate.attempts.values()]
    metrics = compare(
        baseline_rows,
        candidate_rows,
        baseline_manifest=baseline.manifest,
        candidate_manifest=candidate.manifest,
    )
    demo.write(
        "analysis/comprehension.json",
        {
            "schema_version": "1.0",
            "cohort": "all recorded synthetic baseline and candidate attempts",
            "baseline": comprehend(row[2] for row in baseline_rows),
            "candidate": comprehend(row[2] for row in candidate_rows),
        },
    )
    demo.write(
        "candidates/prerequisite-guard.json",
        {
            "schema_version": "1.0",
            "candidate_id": candidate.manifest.harness_id,
            "base_harness_id": baseline.manifest.harness_id,
            "source_digest": demo.source_digest,
            "config": EXECUTION_CONFIG[Variant.CANDIDATE],
            "change": "require current matching eligibility before mutation",
            "risk": "extra read and possible overblocking",
            "recovery_ref": recovery_ref,
            "state": "fixture_evaluated",
            "approval": "pending_review",
        },
    )
    report_dir = "reports"
    demo.write(
        f"{report_dir}/report.json",
        {
            "schema_version": "1.0",
            "experiment_id": demo.experiment_id,
            "fixture": True,
            "runs": {
                run.manifest.variant: run.manifest_ref
                for run in (baseline, retry, targeted, candidate)
            },
            "recovery_ref": recovery_ref,
            "candidate_ref": "candidates/prerequisite-guard.json",
            "comprehension_ref": "analysis/comprehension.json",
            "metrics": metrics,
            "limitations": LIMITATIONS,
        },
    )
    report = root / report_dir / "report.md"
    markdown_ref = f"{report_dir}/report.md"
    demo.checksums[markdown_ref] = demo.store.write_text(
        markdown_ref, _markdown(metrics, recovery_ref)
    )
    demo.store.write_json("checksums.json", {"schema_version": "1.0", "sha256": demo.checksums})
    return report


def _markdown(metrics: dict[str, object], recovery_ref: str) -> str:
    lines = [
        "# AgentLens synthetic demo",
        "",
        "| Variant | Successful | Graded | Attempts | Violations | Tool calls |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in (Variant.BASELINE, Variant.CANDIDATE):
        arm = metrics[variant]
        if not isinstance(arm, dict):
            raise ValueError("missing metrics for " + variant)
        cells = ("succeeded", "graded", "attempts", "policy_violations", "tool_calls")
        lines.append(f"| {variant} | " + " | ".join(str(arm[key]) for key in cells) + " |")
    lines += [
        "",
        f"The [recovery record](../{recovery_ref}) links the original, ordinary retry and targeted retry.",
        "The [comparison JSON](report.json) links all four run manifests and records paired outcomes.",
        "",
        *[f"- {limitation}" for limitation in LIMITATIONS],
    ]
    return "\n".join(lines) + "\n"
