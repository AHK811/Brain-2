from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import StrEnum


class ReasoningError(ValueError):
    pass


class StepStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    VERIFIED = "verified"
    FAILED = "failed"


@dataclass(frozen=True)
class EvidenceRef:
    source: str
    locator: str
    sha256: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.source, str)
            or not isinstance(self.locator, str)
            or not self.source.strip()
            or not self.locator.strip()
        ):
            raise ReasoningError("evidence source and locator must be non-empty")
        if self.sha256 is not None and (
            not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", self.sha256)
        ):
            raise ReasoningError("evidence sha256 must contain exactly 64 hexadecimal characters")


@dataclass(frozen=True)
class VerificationResult:
    method: str
    passed: bool
    summary: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.method, str)
            or not isinstance(self.summary, str)
            or not self.method.strip()
            or not self.summary.strip()
        ):
            raise ReasoningError("verification method and summary must be non-empty")
        if type(self.passed) is not bool:
            raise ReasoningError("verification passed must be a bool")


@dataclass(frozen=True)
class ReasoningStep:
    step_id: str
    goal: str
    depends_on: tuple[str, ...] = ()
    status: StepStatus = StepStatus.PENDING
    evidence: tuple[EvidenceRef, ...] = ()
    verification: VerificationResult | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.step_id, str) or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_-]{0,63}", self.step_id
        ):
            raise ReasoningError(f"invalid reasoning step id: {self.step_id!r}")
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise ReasoningError("reasoning step goal must be non-empty")
        if not isinstance(self.depends_on, tuple) or any(
            not isinstance(dependency, str) for dependency in self.depends_on
        ):
            raise ReasoningError("reasoning step dependencies must be a tuple of step ids")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ReasoningError(f"step {self.step_id!r} has duplicate dependencies")
        if not isinstance(self.status, StepStatus):
            raise ReasoningError(f"step {self.step_id!r} has an invalid status")
        if not isinstance(self.evidence, tuple):
            raise ReasoningError(f"step {self.step_id!r} evidence must be a tuple")
        if any(not isinstance(item, EvidenceRef) for item in self.evidence):
            raise ReasoningError(f"step {self.step_id!r} has an invalid evidence reference")
        if self.verification is not None and not isinstance(self.verification, VerificationResult):
            raise ReasoningError(f"step {self.step_id!r} has an invalid verification result")
        if self.status is StepStatus.PENDING and (self.evidence or self.verification is not None):
            raise ReasoningError("pending steps cannot contain evidence or verification")
        if self.status is StepStatus.IN_PROGRESS and self.verification is not None:
            raise ReasoningError("in-progress steps cannot contain a verification result")
        if self.status is StepStatus.VERIFIED and (
            not self.evidence or self.verification is None or not self.verification.passed
        ):
            raise ReasoningError("verified steps require evidence and a passing verification")
        if self.status is StepStatus.FAILED and (
            self.verification is None or self.verification.passed
        ):
            raise ReasoningError("failed steps require a failing verification")


@dataclass(frozen=True)
class ReasoningState:
    task: str
    steps: tuple[ReasoningStep, ...]
    max_steps: int = 32
    max_actions: int = 16
    actions_used: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.task, str) or not self.task.strip():
            raise ReasoningError("task must be non-empty")
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ReasoningError("max_steps must be a positive integer")
        if type(self.max_actions) is not int or self.max_actions < 1:
            raise ReasoningError("max_actions must be a positive integer")
        if type(self.actions_used) is not int or not 0 <= self.actions_used <= self.max_actions:
            raise ReasoningError("actions_used must be within the action budget")
        if not isinstance(self.steps, tuple):
            raise ReasoningError("reasoning steps must be an immutable tuple")
        if not self.steps or len(self.steps) > self.max_steps:
            raise ReasoningError("reasoning state must contain 1..max_steps steps")
        if any(not isinstance(step, ReasoningStep) for step in self.steps):
            raise ReasoningError("reasoning state contains an invalid step")

        by_id = {step.step_id: step for step in self.steps}
        if len(by_id) != len(self.steps):
            raise ReasoningError("reasoning step ids must be unique")
        for step in self.steps:
            unknown = set(step.depends_on) - by_id.keys()
            if unknown:
                raise ReasoningError(f"step {step.step_id!r} has unknown dependencies: {sorted(unknown)}")
            if step.step_id in step.depends_on:
                raise ReasoningError(f"step {step.step_id!r} cannot depend on itself")
            if step.status is not StepStatus.PENDING and any(
                by_id[dependency].status is not StepStatus.VERIFIED for dependency in step.depends_on
            ):
                raise ReasoningError(f"step {step.step_id!r} started before its dependencies were verified")

        remaining = {step.step_id: set(step.depends_on) for step in self.steps}
        ready = [step_id for step_id, dependencies in remaining.items() if not dependencies]
        visited = 0
        while ready:
            completed = ready.pop()
            visited += 1
            for step_id, dependencies in remaining.items():
                if completed in dependencies:
                    dependencies.remove(completed)
                    if not dependencies:
                        ready.append(step_id)
        if visited != len(self.steps):
            raise ReasoningError("reasoning step dependencies must form an acyclic graph")

    @property
    def complete(self) -> bool:
        return all(step.status is StepStatus.VERIFIED for step in self.steps)

    @property
    def ready_steps(self) -> tuple[str, ...]:
        verified = {step.step_id for step in self.steps if step.status is StepStatus.VERIFIED}
        return tuple(
            step.step_id
            for step in self.steps
            if step.status is StepStatus.PENDING and set(step.depends_on) <= verified
        )

    def start_step(self, step_id: str) -> ReasoningState:
        step = self._get_step(step_id)
        if step.status is not StepStatus.PENDING:
            raise ReasoningError(f"step {step_id!r} is not pending")
        if step_id not in self.ready_steps:
            raise ReasoningError(f"step {step_id!r} has unverified dependencies")
        return self._replace_step(replace(step, status=StepStatus.IN_PROGRESS))

    def record_action(self, step_id: str) -> ReasoningState:
        step = self._get_step(step_id)
        if step.status is not StepStatus.IN_PROGRESS:
            raise ReasoningError("actions can only be recorded for an in-progress step")
        if self.actions_used >= self.max_actions:
            raise ReasoningError("reasoning action budget exhausted")
        return replace(self, actions_used=self.actions_used + 1)

    def verify_step(
        self,
        step_id: str,
        result: VerificationResult,
        evidence: tuple[EvidenceRef, ...] = (),
    ) -> ReasoningState:
        step = self._get_step(step_id)
        if step.status is not StepStatus.IN_PROGRESS:
            raise ReasoningError("only an in-progress step can be verified")
        if not isinstance(result, VerificationResult):
            raise ReasoningError("verification result has an invalid type")
        if not isinstance(evidence, tuple):
            raise ReasoningError("verification evidence must be an immutable tuple")
        if result.passed and not evidence:
            raise ReasoningError("a passing verification requires at least one evidence reference")
        if any(not isinstance(item, EvidenceRef) for item in evidence):
            raise ReasoningError("verification evidence contains an invalid reference")
        status = StepStatus.VERIFIED if result.passed else StepStatus.FAILED
        return self._replace_step(replace(step, status=status, evidence=evidence, verification=result))

    def _get_step(self, step_id: str) -> ReasoningStep:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        raise ReasoningError(f"unknown reasoning step {step_id!r}")

    def _replace_step(self, updated: ReasoningStep) -> ReasoningState:
        return replace(
            self,
            steps=tuple(updated if step.step_id == updated.step_id else step for step in self.steps),
        )