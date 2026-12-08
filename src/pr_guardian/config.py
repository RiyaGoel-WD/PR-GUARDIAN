"""Configuration loader reading environment variables and optional .env files."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    llm_provider: str = Field(default="gemini")
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")
    github_token: str = Field(default="")
    github_api_url: str = Field(default="https://api.github.com")
    log_level: str = Field(default="INFO")
    request_timeout_seconds: int = Field(default=30, ge=1)


def load_settings(
    env_file: str | Path | None = None,
    *,
    use_dotenv: bool = True,
) -> Settings:
    """Load settings from environment variables (and optionally a .env file).

    Keeping dotenv loading explicit lets tests isolate themselves from any local .env file.
    """
    if use_dotenv:
        load_dotenv(dotenv_path=env_file, override=False)

    timeout_raw = os.getenv("REQUEST_TIMEOUT_SECONDS", "30")
    try:
        timeout = int(timeout_raw)
    except ValueError:
        timeout = 30

    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        github_token=os.getenv("GITHUB_TOKEN", "").strip(),
        github_api_url=os.getenv("GITHUB_API_URL", "https://api.github.com").strip().rstrip("/"),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        request_timeout_seconds=timeout,
    )
