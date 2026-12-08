"""Unit tests for the single swappable LLM wrapper."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from pydantic import BaseModel

from pr_guardian.config import Settings
from pr_guardian.llm import (
    GeminiProvider,
    LLMCallError,
    LLMClient,
    LLMConfigurationError,
    create_llm_client,
    estimate_cost_usd,
)


class SampleOutput(BaseModel):
    summary: str
    severity: str


def test_estimate_cost_usd_known_and_unknown() -> None:
    cost = estimate_cost_usd("gemini-2.5-flash", input_tokens=1_000_000, output_tokens=500_000)
    assert cost == pytest.approx(0.45)

    preview_cost = estimate_cost_usd(
        "gemini-2.5-flash-preview-04-17",
        input_tokens=1_000_000,
        output_tokens=0,
    )
    assert preview_cost == pytest.approx(0.15)

    assert estimate_cost_usd("custom-local-model", 1000, 1000) == 0.0


def test_llm_client_returns_structured_result_and_logs_metrics(caplog: Any) -> None:
    class FakeProvider:
        def generate_structured(
            self,
            prompt: str,
            response_schema: type[SampleOutput],
            *,
            system_prompt: str | None = None,
            temperature: float = 0.0,
        ) -> tuple[SampleOutput, str, int, int]:
            parsed = response_schema(summary="Looks good", severity="low")
            return parsed, parsed.model_dump_json(), 120, 30

    client = LLMClient(
        provider=FakeProvider(),
        provider_name="gemini",
        model_name="gemini-2.5-flash",
    )

    with caplog.at_level(logging.INFO):
        result = client.call_structured("Review this diff", SampleOutput)

    assert result.parsed.summary == "Looks good"
    assert result.parsed.severity == "low"
    assert result.usage.input_tokens == 120
    assert result.usage.output_tokens == 30
    assert result.usage.total_tokens == 150
    assert result.usage.latency_ms >= 0.0
    assert "input_tokens=120" in caplog.text
    assert "output_tokens=30" in caplog.text
    assert "cost_usd=" in caplog.text


def test_gemini_provider_with_mocked_sdk(mocker: Any) -> None:
    fake_sdk = mocker.MagicMock()
    fake_response = mocker.MagicMock()
    fake_response.parsed = None
    fake_response.text = '{"summary": "Null check missing", "severity": "high"}'
    fake_response.usage_metadata = mocker.MagicMock(
        prompt_token_count=200,
        candidates_token_count=50,
    )
    fake_sdk.models.generate_content.return_value = fake_response

    provider = GeminiProvider(api_key="", model="gemini-2.5-flash", client=fake_sdk)
    parsed, raw_text, input_tokens, output_tokens = provider.generate_structured(
        "Check auth.py",
        SampleOutput,
        system_prompt="Be concise.",
    )

    assert parsed == SampleOutput(summary="Null check missing", severity="high")
    assert '"severity": "high"' in raw_text
    assert input_tokens == 200
    assert output_tokens == 50


def test_gemini_provider_invalid_json_raises_call_error(mocker: Any) -> None:
    fake_sdk = mocker.MagicMock()
    fake_response = mocker.MagicMock()
    fake_response.parsed = None
    fake_response.text = "not valid json"
    fake_sdk.models.generate_content.return_value = fake_response

    provider = GeminiProvider(api_key="", model="gemini-2.5-flash", client=fake_sdk)
    with pytest.raises(LLMCallError):
        provider.generate_structured("Check auth.py", SampleOutput)


def test_create_llm_client_validation() -> None:
    with pytest.raises(LLMConfigurationError):
        create_llm_client(Settings(llm_provider="gemini", gemini_api_key=""))

    with pytest.raises(LLMConfigurationError):
        create_llm_client(Settings(llm_provider="unknown"))
