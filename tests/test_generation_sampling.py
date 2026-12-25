from __future__ import annotations

import pytest
import torch

from brainlab.eval.generate import generate, keep_top_k, keep_top_p
from brainlab.eval.constraints import RegexConstraint
from brainlab.model.reasoning import ReasoningMode, resolve_reasoning_budget

MIXED = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0]])


def kept_indices(logits: torch.Tensor, p: float) -> list[int]:
    masked = keep_top_p(logits, p)[0]
    return [int(index) for index in torch.nonzero(masked > float("-inf")).flatten()]


def nucleus(logits: torch.Tensor, p: float) -> list[int]:
    order = logits[0].argsort(descending=True).tolist()
    probabilities = logits[0].softmax(-1)
    total = 0.0
    chosen: list[int] = []
    for index in order:
        if total >= p:
            break
        chosen.append(int(index))
        total += float(probabilities[index])
    return sorted(chosen)


def test_top_p_keeps_the_smallest_prefix_reaching_p() -> None:
    for p in (0.1, 0.5, 0.665, 0.9, 0.99):
        assert kept_indices(MIXED, p) == nucleus(MIXED, p), f"p={p}"


def test_top_p_of_a_sharp_distribution_keeps_one_token() -> None:
    assert kept_indices(MIXED, 0.5) == [0], "the top token alone already exceeds p"


def test_negative_logits_are_not_masked_away_entirely() -> None:
    all_negative = -MIXED
    assert kept_indices(all_negative, 0.5) == nucleus(all_negative, 0.5)
    assert kept_indices(all_negative, 0.5) == [7], "sorting is by logit, so the max sits at index 7"


def test_kept_tokens_stay_in_their_original_positions() -> None:
    offcentre = torch.tensor([[0.0, 5.0, 1.0]])
    assert kept_indices(offcentre, 0.5) == [1]
    masked = keep_top_p(offcentre, 0.5)
    assert float(masked[0][1]) == 5.0, "scatter must restore the original layout, not permute values"


def test_top_p_boundaries() -> None:
    assert torch.equal(keep_top_p(MIXED, 1.0), MIXED)
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError, match="top_p must be"):
            keep_top_p(MIXED, bad)


def test_kept_mass_is_at_least_p() -> None:
    probabilities = MIXED[0].softmax(-1)
    for p in (0.3, 0.7, 0.95):
        total = float(sum(probabilities[i] for i in kept_indices(MIXED, p)))
        assert total >= p - 1e-6, f"p={p} kept only {total}"


def test_top_k_keeps_the_requested_count() -> None:
    for k in (1, 3, 8):
        assert len(kept_indices(keep_top_k(MIXED, k), 1.0)) == k


class TinyTokenizer:
    vocab_size = 6
    eos_id = 2
    pad_id = 5
    special_tokens = {"thought_start": 3, "thought_end": 4}
    token_bytes = (b"a", b"b", b"", b"<thought>", b"</thought>", b"<pad>")

    @staticmethod
    def special_id(spelling: str) -> int:
        lookup = {"<|thought_start|>": 3, "<|thought_end|>": 4}
        return lookup[spelling]

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        return [1]


class ScriptedModel:
    class Spec:
        context_len = 1024

    spec = Spec()

    def __call__(self, context: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros((1, context.shape[1], TinyTokenizer.vocab_size))
        logits[:, :, 0] = 10.0
        return logits


def test_reasoning_budgets_have_explicit_caps() -> None:
    assert resolve_reasoning_budget("fast").max_thought_tokens == 0
    assert resolve_reasoning_budget("think").max_thought_tokens == 128
    assert resolve_reasoning_budget("deep").max_thought_tokens == 512
    assert resolve_reasoning_budget("auto", difficulty_score=0.1).mode is ReasoningMode.FAST
    assert resolve_reasoning_budget("auto", difficulty_score=0.5).mode is ReasoningMode.THINK
    assert resolve_reasoning_budget("auto", difficulty_score=0.9).mode is ReasoningMode.DEEP


class EarlyCloseModel(ScriptedModel):
    def __call__(self, context: torch.Tensor) -> torch.Tensor:
        ids = context[0].tolist()
        thought_start = ids.index(TinyTokenizer.special_id("<|thought_start|>"))
        thought_body = ids[thought_start + 1:]
        should_close = (
            TinyTokenizer.special_id("<|thought_end|>") not in thought_body
            and thought_body.count(0) >= 3
        )
        logits = torch.zeros((1, context.shape[1], TinyTokenizer.vocab_size))
        logits[:, :, TinyTokenizer.special_id("<|thought_end|>") if should_close else 0] = 10.0
        return logits


def test_early_thought_close_releases_remaining_budget_to_answer() -> None:
    tokenizer = TinyTokenizer()
    produced, stats = generate(
        EarlyCloseModel(),
        [1],
        40,
        0.0,
        0,
        1.0,
        tokenizer.eos_id,
        0,
        torch.device("cpu"),
        torch.float32,
        tokenizer=tokenizer,
        reasoning_mode="think",
    )
    assert stats["thought_tokens"] == 3
    assert stats["answer_tokens"] == 36
    assert stats["generated"] == 40
    assert produced.count(tokenizer.special_id("<|thought_end|>")) == 1


class ConstrainedThinkModel(ScriptedModel):
    def __call__(self, context: torch.Tensor) -> torch.Tensor:
        ids = context[0].tolist()
        start = TinyTokenizer.special_id("<|thought_start|>")
        end = TinyTokenizer.special_id("<|thought_end|>")
        start_index = ids.index(start)
        thought = ids[start_index + 1:]
        if end not in thought:
            should_close = thought.count(0) >= 3
            next_id = end if should_close else 0
        else:
            answer = ids[ids.index(end) + 1:]
            next_id = 2 if answer.count(1) >= 1 else 1
        logits = torch.zeros((1, context.shape[1], TinyTokenizer.vocab_size))
        logits[:, :, next_id] = 10.0
        return logits


def test_regex_constraint_applies_to_answer_not_thought() -> None:
    tokenizer = TinyTokenizer()
    produced, stats = generate(
        ConstrainedThinkModel(),
        [1],
        40,
        0.0,
        0,
        1.0,
        tokenizer.eos_id,
        0,
        torch.device("cpu"),
        torch.float32,
        tokenizer=tokenizer,
        constraint=RegexConstraint("b+"),
        reasoning_mode="think",
    )
    assert stats["thought_tokens"] == 3
    assert stats["answer_tokens"] == 1
    assert stats["constraint_complete"] is True
    assert produced.count(tokenizer.special_id("<|thought_end|>")) == 1
    assert produced[-1] == 1


def test_reasoning_auto_requires_difficulty_score() -> None:
    with pytest.raises(ValueError, match="difficulty_score"):
        resolve_reasoning_budget("auto")


def test_think_generation_forces_a_bounded_thought_to_close() -> None:
    tokenizer = TinyTokenizer()
    produced, stats = generate(
        ScriptedModel(),
        [1],
        150,
        0.0,
        0,
        1.0,
        tokenizer.eos_id,
        0,
        torch.device("cpu"),
        torch.float32,
        tokenizer=tokenizer,
        reasoning_mode="think",
    )
    assert produced[0] == tokenizer.special_id("<|thought_start|>")
    assert stats["thought_tokens"] == 128
    assert stats["answer_tokens"] == 21
    assert produced.count(tokenizer.special_id("<|thought_end|>")) == 1


@pytest.mark.parametrize("max_new", [0, 1])
def test_reasoning_requires_room_for_delimiters_and_an_answer(max_new: int) -> None:
    with pytest.raises(ValueError, match="at least two"):
        generate(
            ScriptedModel(),
            [1],
            max_new,
            0.0,
            0,
            1.0,
            TinyTokenizer.eos_id,
            0,
            torch.device("cpu"),
            torch.float32,
            tokenizer=TinyTokenizer(),
            reasoning_mode="think",
        )


@pytest.mark.skipif(torch.cuda.is_available(), reason="this host has a GPU, so the guard cannot fire")
def test_explicit_cuda_request_is_not_silently_run_on_cpu(tmp_path) -> None:
    from brainlab.eval.generate import main

    with pytest.raises(SystemExit, match="CUDA is unavailable"):
        main(["--model", str(tmp_path / "unused.safetensors"), "--tokenizer-dir", str(tmp_path), "--device", "cuda"])
