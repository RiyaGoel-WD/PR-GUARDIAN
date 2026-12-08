"""Unit tests for configuration loading."""

from __future__ import annotations

from pathlib import Path

from pr_guardian.config import load_settings


def test_load_settings_defaults(monkeypatch) -> None:
    for var in (
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GITHUB_TOKEN",
        "GITHUB_API_URL",
        "LOG_LEVEL",
        "REQUEST_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = load_settings(use_dotenv=False)

    assert settings.llm_provider == "gemini"
    assert settings.gemini_api_key == ""
    assert settings.gemini_model == "gemini-2.5-flash"
    assert settings.github_api_url == "https://api.github.com"
    assert settings.log_level == "INFO"
    assert settings.request_timeout_seconds == 30


def test_load_settings_from_dotenv_and_invalid_timeout(tmp_path: Path, monkeypatch) -> None:
    for var in (
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GITHUB_TOKEN",
        "GITHUB_API_URL",
        "LOG_LEVEL",
        "REQUEST_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LLM_PROVIDER=GEMINI",
                "GEMINI_API_KEY=test-key-123",
                "GITHUB_API_URL=https://api.github.com/",
                "REQUEST_TIMEOUT_SECONDS=not-a-number",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file, use_dotenv=True)

    assert settings.llm_provider == "gemini"
    assert settings.gemini_api_key == "test-key-123"
    assert settings.github_api_url == "https://api.github.com"
    assert settings.request_timeout_seconds == 30
