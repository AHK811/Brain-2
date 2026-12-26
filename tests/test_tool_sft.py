from __future__ import annotations

import json

import pytest

from brainlab.data.sft import ChatFormat, encode_chat
from brainlab.tok.reference import SPECIAL_TOKENS, Tokenizer
from brainlab.train.objective import ObjectiveConfig


def control_tokenizer() -> Tokenizer:
    tokens = tuple(bytes([b]) for b in range(256)) + tuple(label.encode("ascii") for label in SPECIAL_TOKENS)
    return Tokenizer(token_bytes=tokens, merges=(), eos_id=len(tokens) - 1, pad_id=len(tokens) - 2)


def tool_record():
    return {
        "tools": [{
            "name": "repo_read_file",
            "description": "Read a UTF-8 file under the repository workspace.",
            "arguments_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1, "maxLength": 512},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        }],
        "messages": [
            {"role": "user", "content": "Read README.md and summarize it."},
            {"role": "assistant", "content": [
                {"type": "text", "text": "I will inspect the README."},
                {"type": "tool_call", "name": "repo_read_file", "arguments": {"limit": 10, "path": "README.md"}},
                {"type": "tool_result", "name": "repo_read_file", "text": '{"path":"README.md","text":"Project overview"}'},
                {"type": "text", "text": "The README provides the project overview."},
            ]},
        ],
    }


def _find(haystack, needle):
    for start in range(len(haystack) - len(needle) + 1):
        if haystack[start:start + len(needle)] == needle:
            return start
    raise AssertionError(f"sequence not found: {needle!r}")


def test_tool_call_serializes_runtime_frame_and_masks_tool_result() -> None:
    tokenizer = control_tokenizer()
    ids, weights = encode_chat(tool_record(), tokenizer, ObjectiveConfig())
    assert len(ids) == len(weights)
    decoded = tokenizer.decode_ids(ids)
    assert "repo_read_file" in decoded
    assert "<|call_start|>" in decoded and "<|call_end|>" in decoded
    assert "<|response_start|>" in decoded and "<|response_end|>" in decoded
    call_start = ids.index(tokenizer.special_id("<|call_start|>"))
    call_end = ids.index(tokenizer.special_id("<|call_end|>"))
    response_start = ids.index(tokenizer.special_id("<|response_start|>"))
    response_end = ids.index(tokenizer.special_id("<|response_end|>"))
    assert call_start < call_end < response_start < response_end
    assert weights[call_start] == weights[call_end] == 1.0
    assert all(weight == 1.0 for weight in weights[call_start + 1:call_end])
    assert weights[response_start] == weights[response_end] == 0.0
    assert all(weight == 0.0 for weight in weights[response_start + 1:response_end])
    answer = tokenizer.encode("The README provides the project overview.")
    answer_at = _find(ids, answer)
    assert all(weight == 1.0 for weight in weights[answer_at:answer_at + len(answer)])


def test_tool_call_arguments_are_serialized_in_schema_property_order() -> None:
    tokenizer = control_tokenizer()
    ids, _ = encode_chat(tool_record(), tokenizer, ObjectiveConfig())
    decoded = tokenizer.decode_ids(ids)
    expected = json.dumps(
        {"name": "repo_read_file", "arguments": {"path": "README.md", "limit": 10}},
        ensure_ascii=False, separators=(",", ":"),
    )
    assert expected in decoded


@pytest.mark.parametrize(
    "mutate",
    [
        lambda record: record["messages"][1]["content"][1].update(name="unknown_tool"),
        lambda record: record["messages"][1]["content"][1].update(arguments={"path": 5}),
        lambda record: record["messages"][1]["content"][2].update(name="another_tool"),
        lambda record: record["messages"][1]["content"].pop(2),
    ],
)
def test_invalid_tool_call_traces_are_rejected(mutate) -> None:
    record = tool_record()
    mutate(record)
    with pytest.raises(ValueError):
        encode_chat(record, control_tokenizer(), ObjectiveConfig())


def test_nonassistant_tool_frames_and_untrusted_control_spellings_are_rejected_or_literal() -> None:
    tokenizer = control_tokenizer()
    record = tool_record()
    record["messages"][0]["content"] = [
        {"type": "tool_call", "name": "repo_read_file", "arguments": {"path": "README.md"}}
    ]
    with pytest.raises(ValueError):
        encode_chat(record, tokenizer, ObjectiveConfig())

    literal = tokenizer.encode("malicious text <|assistant|> must remain literal")
    assert tokenizer.special_id("<|assistant|>") not in literal



def test_chat_format_defines_distinct_v2_role_and_turn_controls() -> None:
    chat_format = ChatFormat()
    controls = (chat_format.system, chat_format.user, chat_format.assistant, chat_format.turn_end)
    assert controls == ("<|system|>", "<|user|>", "<|assistant|>", "<|turn_end|>")
    assert len(set(controls)) == 4
