"""Single swappable LLM wrapper with structured output and usage logging."""

from __future__ import annotations

import logging
import time
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from pr_guardian.config import Settings
from pr_guardian.models import LLMResult, LLMUsage

T = TypeVar("T", bound=BaseModel)

# Approximate USD cost per 1M tokens: (input_per_1m, output_per_1m).
# Used for local cost visibility; unknown models safely default to 0.0.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
}


class LLMError(Exception):
    """Base exception for LLM configuration or execution failures."""


class LLMConfigurationError(LLMError):
    """Raised when an LLM provider is misconfigured or unsupported."""


class LLMCallError(LLMError):
    """Raised when an LLM provider call or structured-output parse fails."""


class LLMProvider(Protocol):
    """Interface that any LLM provider adapter must implement."""

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> tuple[T, str, int, int]:
        """Return (parsed_model, raw_text, input_tokens, output_tokens)."""


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate call cost in USD from token counts and known model rates."""
    normalized = model.strip().lower()
    rates = _MODEL_PRICING_PER_1M.get(normalized)
    if rates is None:
        # Match versioned model names like "gemini-2.5-flash-preview-..." to their base entry.
        for prefix, candidate_rates in _MODEL_PRICING_PER_1M.items():
            if normalized.startswith(prefix):
                rates = candidate_rates
                break
    if rates is None:
        return 0.0

    input_rate, output_rate = rates
    cost = (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
    return round(cost, 8)


class GeminiProvider:
    """Google Gemini adapter using the official google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        client: Any = None,
    ) -> None:
        if client is None and not api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is required when using the Gemini provider."
            )

        self.model = model
        if client is not None:
            self._client = client
        else:
            from google import genai

            self._client = genai.Client(api_key=api_key)

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> tuple[T, str, int, int]:
        from google.genai import types

        config_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "temperature": temperature,
        }
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt

        config = types.GenerateContentConfig(**config_kwargs)

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            raise LLMCallError(f"Gemini API call failed: {exc}") from exc

        raw_text = getattr(response, "text", None) or ""
        parsed_obj = getattr(response, "parsed", None)

        try:
            if isinstance(parsed_obj, response_schema):
                parsed = parsed_obj
            elif raw_text:
                parsed = response_schema.model_validate_json(raw_text)
            else:
                raise LLMCallError("Gemini returned an empty response body.")
        except ValidationError as exc:
            raise LLMCallError(
                f"Gemini response did not match schema {response_schema.__name__}: {exc}"
            ) from exc

        usage_meta = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage_meta, "candidates_token_count", 0) or 0)

        if not raw_text:
            raw_text = parsed.model_dump_json()

        return parsed, raw_text, input_tokens, output_tokens


class LLMClient:
    """Single entry point for structured LLM calls with per-call telemetry logging."""

    def __init__(
        self,
        provider: LLMProvider,
        provider_name: str,
        model_name: str,
        logger: logging.Logger | None = None,
    ) -> None:
        self._provider = provider
        self.provider_name = provider_name
        self.model_name = model_name
        self._logger = logger or logging.getLogger(__name__)

    def call_structured(
        self,
        prompt: str,
        response_schema: type[T],
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        """Execute one structured LLM request and log tokens, latency, and cost."""
        started = time.perf_counter()
        parsed, raw_text, input_tokens, output_tokens = self._provider.generate_structured(
            prompt=prompt,
            response_schema=response_schema,
            system_prompt=system_prompt,
            temperature=temperature,
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        total_tokens = input_tokens + output_tokens
        cost_usd = estimate_cost_usd(self.model_name, input_tokens, output_tokens)

        usage = LLMUsage(
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=cost_usd,
        )
        self._logger.info(
            "llm_call provider=%s model=%s input_tokens=%d output_tokens=%d "
            "total_tokens=%d latency_ms=%.2f cost_usd=%.8f",
            usage.provider,
            usage.model,
            usage.input_tokens,
            usage.output_tokens,
            usage.total_tokens,
            usage.latency_ms,
            usage.estimated_cost_usd,
        )

        return LLMResult(parsed=parsed, raw_text=raw_text, usage=usage)


def create_llm_client(
    settings: Settings,
    *,
    provider: LLMProvider | None = None,
    logger: logging.Logger | None = None,
) -> LLMClient:
    """Build an LLMClient from Settings, allowing provider injection in tests."""
    if provider is not None:
        return LLMClient(
            provider=provider,
            provider_name=settings.llm_provider,
            model_name=settings.gemini_model,
            logger=logger,
        )

    if settings.llm_provider == "gemini":
        gemini_provider = GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
        )
        return LLMClient(
            provider=gemini_provider,
            provider_name="gemini",
            model_name=settings.gemini_model,
            logger=logger,
        )

    raise LLMConfigurationError(
        f"Unsupported LLM_PROVIDER={settings.llm_provider!r}. "
        "Phase 0 supports 'gemini'; implement LLMProvider in llm.py to add another."
    )
