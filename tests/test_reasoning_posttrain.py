from __future__ import annotations

import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest
import torch

from brainlab.data.sft import encode_chat, format_reasoning_example
from brainlab.eval.reasoning_runtime import verify_completion
from brainlab.tok.reference import SPECIAL_TOKENS, Tokenizer
from brainlab.train.grpo import (
    grpo_loss,
    grpo_update,
    group_relative_advantages,
    response_log_probs,
)
from brainlab.train.objective import ObjectiveConfig


def byte_tokenizer() -> Tokenizer:
    tokens = tuple(bytes([byte]) for byte in range(256)) + tuple(
        token.encode("ascii") for token in SPECIAL_TOKENS
    )
    return Tokenizer(tokens, (), len(tokens) - 1, len(tokens) - 2)


def find_subsequence(values: list[int], needle: list[int]) -> int:
    return next(index for index in range(len(values)) if values[index : index + len(needle)] == needle)


def test_reasoning_triple_formats_and_masks_prompt_and_thought_loss() -> None:
    tokenizer = byte_tokenizer()
    record = format_reasoning_example("Compute 4 + 5", "Add the two values.", "9", "Recompute: 9.")
    ids, weights = encode_chat(record, tokenizer, ObjectiveConfig(thought_weight=2.0))

    trace = tokenizer.encode("Add the two values.")
    trace_start = find_subsequence(ids, trace)
    prompt = tokenizer.encode("Compute 4 + 5")
    prompt_start = find_subsequence(ids, prompt)
    verify = tokenizer.encode("Recompute: 9.")
    verify_start = find_subsequence(ids, verify)
    answer = tokenizer.encode("9")
    answer_marker = tokenizer.encode("<answer>9</answer>")
    answer_start = find_subsequence(ids, answer_marker) + len(tokenizer.encode("<answer>"))

    assert weights[prompt_start : prompt_start + len(prompt)] == [0.0] * len(prompt)
    assert weights[trace_start : trace_start + len(trace)] == [2.0] * len(trace)
    assert weights[verify_start : verify_start + len(verify)] == [1.0] * len(verify)
    assert weights[answer_start : answer_start + len(answer)] == [1.0]
    assert tokenizer.vocab_size == 256 + len(SPECIAL_TOKENS)


def test_reasoning_formatter_rejects_marker_injection_and_empty_required_fields() -> None:
    with pytest.raises(ValueError, match="structural markers"):
        format_reasoning_example("p", "bad </think> trace", "answer")
    with pytest.raises(ValueError, match="final_answer"):
        format_reasoning_example("p", "trace", " ")


def test_group_relative_advantages_are_per_prompt_and_constant_groups_are_zero() -> None:
    rewards = torch.tensor([[0.0, 1.0, 2.0], [4.0, 4.0, 4.0]])
    advantages = group_relative_advantages(rewards)

    assert torch.allclose(advantages[0].mean(), torch.tensor(0.0), atol=1e-6)
    assert advantages[0, 0] < advantages[0, 1] < advantages[0, 2]
    assert torch.equal(advantages[1], torch.zeros(3))


def test_grpo_clips_policy_ratio_and_masks_padding() -> None:
    policy = torch.log(torch.tensor([[1.3, 9.0], [0.8, 8.0]])).requires_grad_()
    old = torch.zeros_like(policy)
    reference = torch.zeros_like(policy)
    mask = torch.tensor([[True, False], [True, False]])
    result = grpo_loss(
        policy,
        old,
        reference,
        torch.tensor([1.0, -1.0]),
        mask,
        clip_epsilon=0.2,
        kl_coefficient=0.0,
    )

    assert torch.allclose(result.policy_loss, torch.tensor(-0.2), atol=1e-6)
    assert result.clip_fraction.item() == pytest.approx(0.5)
    result.loss.backward()
    assert policy.grad is not None
    assert torch.equal(policy.grad[:, 1], torch.zeros(2))


def test_response_log_probs_shift_targets_and_ignore_prompt_tokens() -> None:
    logits = torch.tensor([[[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
    ids = torch.tensor([[0, 1, 2]])
    response_mask = torch.tensor([[False, True, True]])

    log_probs, shifted_mask = response_log_probs(logits, ids, response_mask)

    assert shifted_mask.tolist() == [[True, True]]
    assert log_probs.shape == (1, 2)
    assert log_probs[0, 0] > log_probs[0, 1]


def test_grpo_rejects_mismatched_shapes_and_empty_responses() -> None:
    values = torch.zeros((2, 3))
    with pytest.raises(ValueError, match="response_mask"):
        grpo_loss(values, values, values, torch.ones(2), torch.ones((2, 3)))
    with pytest.raises(ValueError, match="one response token"):
        grpo_loss(values, values, values, torch.ones(2), torch.zeros((2, 3), dtype=torch.bool))


def test_grpo_update_applies_one_optimizer_step_against_frozen_reference() -> None:
    policy = torch.nn.Sequential(torch.nn.Embedding(4, 8), torch.nn.Linear(8, 4))
    reference = copy.deepcopy(policy)
    input_ids = torch.tensor([[0, 1, 2], [0, 2, 1]])
    response_mask = torch.tensor([[False, True, True], [False, True, True]])
    with torch.no_grad():
        old_log_probs, _ = response_log_probs(policy(input_ids), input_ids, response_mask)
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    before = [parameter.detach().clone() for parameter in policy.parameters()]

    result = grpo_update(
        policy,
        reference,
        optimizer,
        input_ids,
        old_log_probs,
        torch.tensor([1.0, -1.0]),
        response_mask,
        kl_coefficient=0.0,
    )

    assert torch.isfinite(result.loss)
    assert any(not torch.equal(old, new) for old, new in zip(before, policy.parameters()))
    assert all(parameter.grad is None for parameter in reference.parameters())


def test_python_client_uses_bounded_loopback_http_protocol() -> None:
    received: list[dict[str, object]] = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = b'{"format_reward":1.0,"logic_reward":1.0,"reward":1.0,"answer":"5","issues":[]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    response = verify_completion(
        "<think>calculate</think><verify>recheck</verify><answer>5</answer>",
        "5",
        required_phrases=("5",),
        port=server.server_port,
    )
    thread.join(timeout=2)
    server.server_close()

    assert response["reward"] == 1.0
    assert received == [
        {
            "completion": "<think>calculate</think><verify>recheck</verify><answer>5</answer>",
            "expected_answer": "5",
            "required_phrases": ["5"],
            "forbidden_phrases": [],
        }
    ]


def test_python_client_rejects_non_loopback_and_oversized_requests() -> None:
    with pytest.raises(ValueError, match="loopback"):
        verify_completion("x", host="192.0.2.1")
    with pytest.raises(ValueError, match="64 KiB"):
        verify_completion("x" * (64 * 1024))