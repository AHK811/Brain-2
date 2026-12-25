from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from brainlab.spec.config import load_model_spec
from brainlab.tok.reference import SPECIAL_TOKENS, Tokenizer, write_bin
from brainlab.tok.verify import HOSTILE, main, probe_texts, verify_tokenizer


def v2_tokenizer() -> Tokenizer:
    tokens = tuple(bytes([b]) for b in range(256)) + tuple(label.encode("ascii") for label in SPECIAL_TOKENS)
    return Tokenizer(token_bytes=tokens, merges=(), eos_id=len(tokens) - 1, pad_id=len(tokens) - 2)


def v1_tokenizer() -> Tokenizer:
    tokens = tuple(bytes([b]) for b in range(256)) + (b"<pad>", b"<eos>")
    return Tokenizer(token_bytes=tokens, merges=(), eos_id=257, pad_id=256)


def write_dir(path: Path, tokenizer: Tokenizer) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    write_bin(tokenizer, path / "tokenizer.bin")
    return path


def test_a_v2_artifact_passes_every_contract(tmp_path: Path) -> None:
    report = verify_tokenizer(v2_tokenizer(), load_model_spec())
    assert report["problems"] == []
    assert report["format_version"] == 2 and report["vocab_size"] == 270
    assert len(report["sha256"]) == 64
    assert main([str(write_dir(tmp_path / "tok", v2_tokenizer())), "--json"]) == 0


def test_a_two_special_artifact_is_rejected_as_not_v2() -> None:
    report = verify_tokenizer(v1_tokenizer(), load_model_spec())
    assert any("format version 1" in problem for problem in report["problems"])
    assert any("not pinned at id" in problem for problem in report["problems"])


def test_vocab_wider_than_the_model_head_is_rejected() -> None:
    spec = dataclasses.replace(load_model_spec(), vocab_size=100)
    report = verify_tokenizer(v2_tokenizer(), spec)
    assert any("exceeds the model head width" in problem for problem in report["problems"])


def test_identity_comparison_accepts_a_copy_and_rejects_a_different_layout(tmp_path: Path, capsys) -> None:
    first = write_dir(tmp_path / "a", v2_tokenizer())
    second = write_dir(tmp_path / "b", v2_tokenizer())
    assert main([str(first), str(second), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["identical"] is True
    old = write_dir(tmp_path / "c", v1_tokenizer())
    assert main([str(first), str(old), "--json"]) == 1
    document = json.loads(capsys.readouterr().out)
    assert document["identical"] is False
    assert any("identity differs" in problem for problem in document["reports"][0]["problems"])


def test_probe_corpus_covers_structured_and_hostile_text() -> None:
    texts = probe_texts()
    assert HOSTILE in texts
    assert any('{"name":' in text for text in texts)
    assert any("\n" in text for text in texts)
    assert any(not text.isascii() for text in texts)
    assert any(text == "" for text in texts)


def test_main_requires_one_or_two_directories(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main([])
    with pytest.raises(SystemExit):
        main([str(tmp_path), str(tmp_path), str(tmp_path)])
