from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from brainlab.eval.constraints import ConstraintError, schema_pattern, validate_schema

from brainlab.data.pack import PackConfig
from brainlab.data.shards import write_weighted_shards
from brainlab.spec.config import load_raw_config
from brainlab.tok.reference import Tokenizer
from brainlab.train.objective import ObjectiveConfig, control_id, tokenizer_provenance
from brainlab.model.reasoning import ReasoningMode, reasoning_mode_instruction


@dataclass(frozen=True)
class ChatFormat:
    system: str = "<|system|>"
    user: str = "<|user|>"
    assistant: str = "<|assistant|>"
    turn_end: str = "<|turn_end|>"


def _tool_schemas(record: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    raw_tools = record.get("tools", [])
    if not isinstance(raw_tools, list):
        raise ValueError("tools must be a list")
    schemas: dict[str, Mapping[str, Any]] = {}
    for item in raw_tools:
        if not isinstance(item, dict) or set(item) - {"name", "description", "arguments_schema"}:
            raise ValueError("tool definitions require name and arguments_schema")
        name = item.get("name")
        schema = item.get("arguments_schema")
        if not isinstance(name, str) or not name or name in schemas:
            raise ValueError("tool names must be non-empty and unique")
        if not isinstance(schema, Mapping) or schema.get("type") != "object":
            raise ValueError(f"tool {name!r} requires an object arguments schema")
        try:
            schema_pattern(schema)
        except ConstraintError as exc:
            raise ValueError(f"tool {name!r} has an unsupported arguments schema: {exc}") from exc
        schemas[name] = schema
    return schemas


def _order_by_schema(value: Any, schema: Mapping[str, Any]) -> Any:
    kind = schema.get("type")
    if kind == "object":
        properties = schema.get("properties", {})
        return {
            key: _order_by_schema(value[key], properties[key])
            for key in properties
            if key in value
        }
    if kind == "array":
        return [_order_by_schema(item, schema["items"]) for item in value]
    return value


def encode_chat(
    record: Mapping[str, Any],
    tokenizer: Any,
    objective: ObjectiveConfig,
    chat_format: ChatFormat = ChatFormat(),
) -> tuple[list[int], list[float]]:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("chat_sft requires a non-empty messages list")
    tool_schemas = _tool_schemas(record)
    effort = record.get("reasoning_effort")
    if effort is not None:
        try:
            selected_effort = ReasoningMode(effort)
        except (TypeError, ValueError):
            raise ValueError("reasoning_effort must be fast, think or deep") from None
        if selected_effort is ReasoningMode.AUTO:
            raise ValueError("AUTO reasoning is an inference policy, not a fixed SFT label")
        messages = [{"role": "system", "content": reasoning_mode_instruction(selected_effort)}, *messages]
    roles = {role: control_id(tokenizer, getattr(chat_format, role)) for role in ("system", "user", "assistant")}
    turn_end = control_id(tokenizer, chat_format.turn_end)
    if len(set([*roles.values(), turn_end])) != 4:
        raise ValueError("chat role and turn-end controls must be distinct")
    ids: list[int] = []
    weights: list[float] = []
    has_assistant = False
    last_assistant = False
    pending_tool: str | None = None
    call_start = call_end = response_start = response_end = None

    for message in messages:
        if not isinstance(message, dict) or set(message) - {"role", "content"}:
            raise ValueError("messages contain only role and content")
        role = message.get("role")
        if role not in roles:
            raise ValueError(f"unsupported chat role {role!r}")
        assistant = role == "assistant"
        if pending_tool is not None and not assistant:
            raise ValueError("a tool call must be followed by its matching assistant tool result")
        last_assistant = assistant
        has_assistant |= assistant
        ids.append(roles[role])
        weights.append(0.0)
        content = message.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        if not isinstance(parts, list):
            raise ValueError("content must be text or a list of typed text/thought/tool parts")

        for part in parts:
            if not isinstance(part, dict) or not isinstance(part.get("type"), str):
                raise ValueError("content parts require a string type")
            kind = part["type"]
            if kind in {"text", "thought"}:
                if set(part) != {"type", "text"} or not isinstance(part["text"], str):
                    raise ValueError("text/thought parts require exactly type and text")
                if kind == "thought" and not assistant:
                    raise ValueError("thought parts are allowed only in assistant turns")
                if kind == "thought":
                    ids.append(control_id(tokenizer, objective.thought_start))
                    weights.append(1.0)
                encoded = list(tokenizer.encode(part["text"], allow_special=False))
                ids.extend(encoded)
                weight = objective.thought_weight if kind == "thought" else float(assistant)
                weights.extend([weight] * len(encoded))
                if kind == "thought":
                    ids.append(control_id(tokenizer, objective.thought_end))
                    weights.append(1.0)
                continue

            if kind in {"reasoning", "verification", "answer"}:
                if not assistant or set(part) != {"type", "text"} or not isinstance(part["text"], str):
                    raise ValueError(f"{kind} parts require assistant text")
                markers = {
                    "reasoning": ("<think>", "</think>"),
                    "verification": ("<verify>", "</verify>"),
                    "answer": ("<answer>", "</answer>"),
                }
                start_marker, end_marker = markers[kind]
                if any(marker in part["text"] for pair in markers.values() for marker in pair):
                    raise ValueError(f"{kind} content cannot contain structural markers")
                start_ids = list(tokenizer.encode(start_marker, allow_special=False))
                ids.extend(start_ids)
                weights.extend([1.0] * len(start_ids))
                encoded = list(tokenizer.encode(part["text"], allow_special=False))
                ids.extend(encoded)
                weight = objective.thought_weight if kind == "reasoning" else 1.0
                weights.extend([weight] * len(encoded))
                end_ids = list(tokenizer.encode(end_marker, allow_special=False))
                ids.extend(end_ids)
                weights.extend([1.0] * len(end_ids))
                continue

            if kind == "tool_call":
                if not assistant:
                    raise ValueError("tool calls are allowed only in assistant turns")
                if pending_tool is not None:
                    raise ValueError("only one outstanding tool call is supported")
                if set(part) != {"type", "name", "arguments"}:
                    raise ValueError("tool_call parts require exactly type, name and arguments")
                name = part["name"]
                arguments = part["arguments"]
                if not isinstance(name, str) or name not in tool_schemas:
                    raise ValueError("tool call names must match a declared tool")
                if not isinstance(arguments, dict):
                    raise ValueError("tool call arguments must be an object")
                schema = tool_schemas[name]
                try:
                    validate_schema(arguments, schema)
                except ConstraintError as exc:
                    raise ValueError(f"tool call arguments do not match {name!r}: {exc}") from exc
                ordered_arguments = _order_by_schema(arguments, schema)
                payload = json.dumps(
                    {"name": name, "arguments": ordered_arguments},
                    ensure_ascii=False, separators=(",", ":"), allow_nan=False,
                )
                call_start = call_start if call_start is not None else control_id(tokenizer, "<|call_start|>")
                call_end = call_end if call_end is not None else control_id(tokenizer, "<|call_end|>")
                ids.append(call_start)
                weights.append(1.0)
                encoded = list(tokenizer.encode(payload, allow_special=False))
                ids.extend(encoded)
                weights.extend([1.0] * len(encoded))
                ids.append(call_end)
                weights.append(1.0)
                pending_tool = name
                continue

            if kind == "tool_result":
                if not assistant:
                    raise ValueError("tool results are allowed only in assistant training traces")
                if pending_tool is None:
                    raise ValueError("tool result has no preceding tool call")
                if set(part) != {"type", "name", "text"} or not isinstance(part["text"], str):
                    raise ValueError("tool_result parts require exactly type, name and text")
                if part["name"] != pending_tool:
                    raise ValueError("tool result name does not match the outstanding tool call")
                response_start = response_start if response_start is not None else control_id(tokenizer, "<|response_start|>")
                response_end = response_end if response_end is not None else control_id(tokenizer, "<|response_end|>")
                ids.append(response_start)
                weights.append(0.0)
                encoded = list(tokenizer.encode(part["text"], allow_special=False))
                ids.extend(encoded)
                weights.extend([0.0] * len(encoded))
                ids.append(response_end)
                weights.append(0.0)
                pending_tool = None
                continue

            raise ValueError(f"unsupported content part type {kind!r}")

        if pending_tool is not None:
            raise ValueError("each tool call must have a matching tool result in the same assistant turn")
        ids.append(turn_end)
        weights.append(float(assistant))
    if not has_assistant:
        raise ValueError("chat_sft requires at least one assistant turn")
    ids.append(tokenizer.eos_id)
    weights.append(float(last_assistant))
    return ids, weights


def format_reasoning_example(
    problem: str,
    reasoning_trace: str,
    final_answer: str,
    verification_trace: str = "No independent check was supplied.",
) -> dict[str, Any]:
    """Format a reasoning triple without expanding the checkpoint vocabulary."""
    fields = {
        "problem": problem,
        "reasoning_trace": reasoning_trace,
        "final_answer": final_answer,
        "verification_trace": verification_trace,
    }
    for name, value in fields.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    markers = ("<think>", "</think>", "<verify>", "</verify>", "<answer>", "</answer>")
    if any(marker in value for value in fields.values() for marker in markers):
        raise ValueError("reasoning example content cannot contain structural markers")
    return {
        "messages": [
            {"role": "user", "content": problem},
            {
                "role": "assistant",
                "content": [
                    {"type": "reasoning", "text": reasoning_trace},
                    {"type": "verification", "text": verification_trace},
                    {"type": "answer", "text": final_answer},
                ],
            },
        ]
    }


def pack_chats(
    records: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    cfg: PackConfig,
    objective: ObjectiveConfig,
    chat_format: ChatFormat = ChatFormat(),
) -> tuple[np.ndarray, np.ndarray]:
    if cfg.eos_id != tokenizer.eos_id:
        raise ValueError("pack eos_id differs from tokenizer")
    tokens: list[int] = []
    weights: list[float] = []
    for record in records:
        ids, mask = encode_chat(record, tokenizer, objective, chat_format)
        tokens.extend(ids)
        weights.extend(mask)
    if not tokens:
        raise ValueError("no chat records to pack")
    padding = (-(len(tokens) + 1)) % cfg.seq_len + 1
    tokens.extend([tokenizer.pad_id] * padding)
    weights.extend([0.0] * padding)
    return np.asarray(tokens, dtype=np.int64), np.asarray(weights, dtype=np.float32)


def prepare_sft(
    inputs: Sequence[Path],
    tokenizer: Any,
    out_dir: Path,
    cfg: PackConfig,
    objective: ObjectiveConfig,
    split: str = "train",
    chat_format: ChatFormat = ChatFormat(),
) -> list[Path]:
    records: list[Mapping[str, Any]] = []
    sources = []
    for path in inputs:
        raw = Path(path).read_bytes()
        sources.append({"file": str(path), "sha256": hashlib.sha256(raw).hexdigest()})
        for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("each JSONL record must be an object")
                encode_chat(record, tokenizer, objective, chat_format)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            records.append(record)
    tokens, weights = pack_chats(records, tokenizer, cfg, objective, chat_format)
    metadata = {
        "data_format": "chat_sft",
        "format_version": 1,
        "chat_format": asdict(chat_format),
        "objective": objective.as_dict(),
        "tokenizer": tokenizer_provenance(tokenizer),
        "sources": sources,
        "records": len(records),
        "labels": "assistant_only",
        "thought_scope": "typed_assistant_content_only; delimiters have ordinary weight",
    }
    return write_weighted_shards(tokens, weights, out_dir, split, cfg, metadata, [str(p) for p in inputs])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pack explicit JSONL chat SFT with assistant-only labels.")
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--shard-tokens", type=int, default=None)
    parser.add_argument("--thought-weight", type=float, default=None)
    parser.add_argument("--thought-start", default=None)
    parser.add_argument("--thought-end", default=None)
    for name, default in asdict(ChatFormat()).items():
        parser.add_argument("--" + name.replace("_", "-") + "-token", default=default)
    args = parser.parse_args(argv)
    raw = load_raw_config()
    tokenizer = Tokenizer.load(args.tokenizer_dir)
    objective_cfg = dict(raw.get("objective", {}))
    for name in ("thought_weight", "thought_start", "thought_end"):
        if getattr(args, name) is not None:
            objective_cfg[name] = getattr(args, name)
    objective = ObjectiveConfig.from_config(objective_cfg)
    seq_len = args.seq_len or int(raw["batch"]["seq_len"])
    cfg = PackConfig(seq_len, args.shard_tokens or int(raw["data"]["shard_tokens"]), tokenizer.eos_id)
    chat_format = ChatFormat(**{name: getattr(args, name + "_token") for name in asdict(ChatFormat())})
    paths = prepare_sft(args.input, tokenizer, args.out, cfg, objective, args.split, chat_format)
    print(json.dumps({"data_format": "chat_sft", "shards": len(paths), "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
