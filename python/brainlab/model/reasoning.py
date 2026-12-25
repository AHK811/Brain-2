from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ReasoningMode(str, Enum):
    FAST = "fast"
    THINK = "think"
    DEEP = "deep"
    AUTO = "auto"


@dataclass(frozen=True)
class ReasoningBudget:
    mode: ReasoningMode
    max_thought_tokens: int
    max_answer_tokens: int

    @property
    def emits_thought(self) -> bool:
        return self.max_thought_tokens > 0


_BUDGETS = {
    ReasoningMode.FAST: (0, 256),
    ReasoningMode.THINK: (128, 512),
    ReasoningMode.DEEP: (512, 1024),
}


def resolve_reasoning_budget(
    mode: str | ReasoningMode,
    *,
    difficulty_score: float | None = None,
) -> ReasoningBudget:
    """Resolve bounded inference budgets; AUTO requires an externally calibrated score."""
    try:
        selected = mode if isinstance(mode, ReasoningMode) else ReasoningMode(mode)
    except ValueError:
        raise ValueError("reasoning mode must be fast, think, deep or auto") from None
    if selected is ReasoningMode.AUTO:
        if difficulty_score is None:
            raise ValueError("auto mode requires a calibrated difficulty_score")
        if not 0.0 <= difficulty_score <= 1.0:
            raise ValueError("difficulty_score must be between 0 and 1")
        selected = (
            ReasoningMode.FAST if difficulty_score < 0.30
            else ReasoningMode.THINK if difficulty_score < 0.75
            else ReasoningMode.DEEP
        )
    thought, answer = _BUDGETS[selected]
    return ReasoningBudget(selected, thought, answer)


def reasoning_mode_instruction(mode: str | ReasoningMode) -> str:
    budget = resolve_reasoning_budget(mode)
    if budget.mode is ReasoningMode.FAST:
        instruction = "Answer directly. Do not generate a deliberate reasoning trace."
    elif budget.mode is ReasoningMode.THINK:
        instruction = "Think carefully within a short reasoning budget, then give a concise answer."
    else:
        instruction = "Use a deeper bounded reasoning and verification budget, then give a concise answer."
    return f"Reasoning mode: {budget.mode.value}. {instruction}"
