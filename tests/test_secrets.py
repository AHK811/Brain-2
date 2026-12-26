from __future__ import annotations

from pathlib import Path

from brainlab.agent.repository import RepositoryWorkspace
from brainlab.security.secrets import contains_probable_secret, redact_probable_secrets


def test_credential_patterns_are_detected_without_exposing_values() -> None:
    samples = [
        "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE",
        "-----BEGIN OPENSSH PRIVATE KEY-----private-material-----END OPENSSH PRIVATE KEY-----",
        "Authorization: Bearer ghp_" + "A" * 36,
        "JWT=eyJ" + "A" * 20 + "." + "B" * 20 + "." + "C" * 20,
    ]
    for sample in samples:
        assert contains_probable_secret(sample)
        redacted = redact_probable_secrets(sample)
        assert "[REDACTED_SECRET]" in redacted
        assert sample not in redacted


def test_placeholders_and_prose_are_not_flagged() -> None:
    assert not contains_probable_secret("API_KEY=your_api_key_here")
    assert not contains_probable_secret("This documentation explains how API keys work.")
    assert not contains_probable_secret("TOKEN=example-token-placeholder")


def test_repository_read_and_search_redact_obvious_credentials(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    secret = "ghp_" + "Z" * 40
    (root / "settings.py").write_text(f"API_TOKEN = '{secret}'\n", encoding="utf-8")
    workspace = RepositoryWorkspace(root)
    read = workspace.read_file("settings.py")["text"]
    assert secret not in read
    assert "[REDACTED_SECRET]" in read
    result = workspace.search_text("API_TOKEN")
    assert result["matches"]
    assert secret not in result["matches"][0]["text"]
