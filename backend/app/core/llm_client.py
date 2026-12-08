"""
Backend-only LLM Client for MediAgent Phase B.
Supports OpenAI, Google Gemini, and Anthropic via httpx with:
- Environment-based API key management (never exposed to frontend or logs)
- Structured JSON extraction and Pydantic schema validation
- Retry with exponential backoff and configurable timeout
- Token, latency, cost, model, and prompt_version telemetry
"""

import json
import time
import logging
from typing import Type, TypeVar, Tuple, Optional, Dict, Any
import httpx
from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.core.prompts import PROMPT_VERSION, SAFETY_SYSTEM_PREAMBLE
from app.schemas.agent_io import LLMCallMetadata

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Approximate USD per 1M tokens for cost tracking (configurable/transparent estimates)
MODEL_PRICING_PER_1M = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "claude-3-5-haiku-latest": (0.80, 4.00),
}


def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.20, 0.80))
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0, 6)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class LLMClient:
    """Unified, schema-validated, backend-only LLM client."""

    def is_configured(self) -> bool:
        provider = (settings.LLM_PROVIDER or "mock").lower()
        if provider == "openai":
            return bool(settings.OPENAI_API_KEY and "your-" not in settings.OPENAI_API_KEY)
        if provider == "gemini":
            return bool(settings.GEMINI_API_KEY and "your-" not in settings.GEMINI_API_KEY)
        if provider == "anthropic":
            return bool(settings.ANTHROPIC_API_KEY and "your-" not in settings.ANTHROPIC_API_KEY)
        return False

    def _call_provider(self, system_prompt: str, user_prompt: str) -> Tuple[str, int, int]:
        provider = (settings.LLM_PROVIDER or "mock").lower()
        model = settings.LLM_MODEL
        timeout = settings.LLM_TIMEOUT_SECONDS
        temp = settings.LLM_TEMPERATURE

        if provider == "openai":
            url = "https://api.openai.com/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": model,
                "temperature": temp,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

        if provider == "gemini":
            gem_model = model if "gemini" in model else "gemini-2.0-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{gem_model}:generateContent"
            headers = {
                "x-goog-api-key": settings.GEMINI_API_KEY,
                "Content-Type": "application/json",
            }
            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": temp,
                    "responseMimeType": "application/json",
                },
            }
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            usage = data.get("usageMetadata", {})
            return (
                text,
                int(usage.get("promptTokenCount", 0)),
                int(usage.get("candidatesTokenCount", 0)),
            )

        if provider == "anthropic":
            ant_model = model if "claude" in model else "claude-3-5-haiku-latest"
            url = "https://api.anthropic.com/v1/messages"
            headers = {
                "x-api-key": settings.ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
            payload = {
                "model": ant_model,
                "max_tokens": 1024,
                "temperature": temp,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            text = data["content"][0]["text"]
            usage = data.get("usage", {})
            return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))

        raise ValueError(f"Unsupported or unconfigured LLM_PROVIDER: {provider}")

    def generate_structured(
        self,
        user_prompt: str,
        schema: Type[T],
        system_prompt: str = SAFETY_SYSTEM_PREAMBLE,
        prompt_version: str = PROMPT_VERSION,
    ) -> Tuple[Optional[T], LLMCallMetadata]:
        """
        Invoke configured LLM provider with retries and validate output against `schema`.
        Returns (None, metadata_with_error) on failure or when unconfigured, so callers
        can cleanly fall back to deterministic safety rules without crashing.
        """
        provider = (settings.LLM_PROVIDER or "mock").lower()
        model = settings.LLM_MODEL

        if not self.is_configured():
            return None, LLMCallMetadata(
                provider=provider,
                model=model,
                prompt_version=prompt_version,
                mode="DETERMINISTIC_FALLBACK",
                error="No live LLM API key configured in backend environment.",
            )

        last_error = ""
        max_attempts = max(1, settings.LLM_MAX_RETRIES + 1)
        t0 = time.perf_counter()

        for attempt in range(max_attempts):
            try:
                raw_text, p_tok, c_tok = self._call_provider(system_prompt, user_prompt)
                parsed = json.loads(_strip_json_fences(raw_text))
                validated = schema.model_validate(parsed)
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                return validated, LLMCallMetadata(
                    provider=provider,
                    model=model,
                    prompt_version=prompt_version,
                    mode="LIVE_LLM",
                    latency_ms=latency_ms,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=p_tok + c_tok,
                    estimated_cost_usd=_estimate_cost(model, p_tok, c_tok),
                )
            except (httpx.HTTPError, json.JSONDecodeError, ValidationError, KeyError, IndexError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("LLM call attempt %d/%d failed: %s", attempt + 1, max_attempts, last_error)
                if attempt < max_attempts - 1:
                    time.sleep(0.5 * (2 ** attempt))

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return None, LLMCallMetadata(
            provider=provider,
            model=model,
            prompt_version=prompt_version,
            mode="DETERMINISTIC_FALLBACK",
            latency_ms=latency_ms,
            error=last_error,
        )


llm_client = LLMClient()
