from __future__ import annotations

import pytest

from brainlab.reasoning import (
    EvidenceRef,
    ReasoningError,
    ReasoningState,
    ReasoningStep,
    StepStatus,
    VerificationResult,
)


def make_state(*, max_actions: int = 2) -> ReasoningState:
    return ReasoningState(
        "Check the proposed result",
        (
            ReasoningStep("derive", "Derive the intermediate result"),
            ReasoningStep("answer", "Check the final result", depends_on=("derive",)),
        ),
        max_actions=max_actions,
    )


def evidence(locator: str) -> EvidenceRef:
    return EvidenceRef("test://arithmetic", locator)


def passed(summary: str = "exact result matched") -> VerificationResult:
    return VerificationResult("exact_match", True, summary)


def test_steps_must_follow_verified_dependencies() -> None:
    state = make_state()
    assert state.ready_steps == ("derive",)
    with pytest.raises(ReasoningError, match="unverified dependencies"):
        state.start_step("answer")

    state = state.start_step("derive")
    state = state.verify_step("derive", passed(), (evidence("step-1"),))
    assert state.ready_steps == ("answer",)
    assert state.start_step("answer").steps[1].status is StepStatus.IN_PROGRESS


def test_completion_requires_evidence_and_passed_verification() -> None:
    state = make_state().start_step("derive")
    with pytest.raises(ReasoningError, match="requires at least one evidence"):
        state.verify_step("derive", passed())
    assert not state.complete

    state = state.verify_step("derive", passed(), (evidence("step-1"),))
    state = state.start_step("answer")
    state = state.verify_step("answer", passed("final result checked"), (evidence("final"),))
    assert state.complete


def test_failed_verification_is_terminal_and_blocks_dependents() -> None:
    state = make_state().start_step("derive")
    state = state.verify_step("derive", VerificationResult("exact_match", False, "mismatch"))

    assert state.steps[0].status is StepStatus.FAILED
    assert not state.complete
    assert state.ready_steps == ()
    with pytest.raises(ReasoningError, match="unverified dependencies"):
        state.start_step("answer")


def test_actions_are_bounded_and_only_count_for_active_steps() -> None:
    state = make_state(max_actions=1)
    with pytest.raises(ReasoningError, match="in-progress"):
        state.record_action("derive")

    state = state.start_step("derive").record_action("derive")
    with pytest.raises(ReasoningError, match="budget exhausted"):
        state.record_action("derive")


@pytest.mark.parametrize(
    "steps",
    [
        (ReasoningStep("same", "first"), ReasoningStep("same", "second")),
        (ReasoningStep("missing", "goal", depends_on=("unknown",)),),
        (ReasoningStep("self", "goal", depends_on=("self",)),),
        (
            ReasoningStep("first", "goal", depends_on=("second",)),
            ReasoningStep("second", "goal", depends_on=("first",)),
        ),
    ],
)
def test_invalid_dependency_graphs_are_rejected(steps: tuple[ReasoningStep, ...]) -> None:
    with pytest.raises(ReasoningError):
        ReasoningState("task", steps)


def test_evidence_digest_and_verification_metadata_are_validated() -> None:
    with pytest.raises(ReasoningError, match="64 hexadecimal"):
        EvidenceRef("source", "line 1", "not-a-digest")
    with pytest.raises(ReasoningError, match="must be a bool"):
        VerificationResult("test", 1, "passed")  # type: ignore[arg-type]


def test_reasoning_state_enforces_step_budget() -> None:
    with pytest.raises(ReasoningError, match="max_steps must be a positive"):
        ReasoningState("task", (ReasoningStep("one", "goal"),), max_steps=0)
    with pytest.raises(ReasoningError, match="1..max_steps"):
        ReasoningState(
            "task",
            (ReasoningStep("one", "goal"), ReasoningStep("two", "goal")),
            max_steps=1,
        )


def test_reasoning_records_reject_mutable_or_malformed_collections() -> None:
    with pytest.raises(ReasoningError, match="tuple of step ids"):
        ReasoningStep("step", "goal", depends_on=["other"])  # type: ignore[arg-type]
    with pytest.raises(ReasoningError, match="immutable tuple"):
        ReasoningState("task", [ReasoningStep("step", "goal")])  # type: ignore[arg-type]
    with pytest.raises(ReasoningError, match="immutable tuple"):
        make_state().start_step("derive").verify_step(
            "derive", passed(), [evidence("step-1")]  # type: ignore[arg-type]
        )
    with pytest.raises(ReasoningError, match="invalid verification result"):
        ReasoningStep(
            "step",
            "goal",
            status=StepStatus.VERIFIED,
            evidence=(evidence("step-1"),),
            verification=object(),  # type: ignore[arg-type]
        )