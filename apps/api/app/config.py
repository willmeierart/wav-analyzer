"""Runtime configuration, read from environment variables (and an optional .env).

The LLM narrative is opt-in: if no API key is configured the engine silently
falls back to the deterministic summary, so the app always works offline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()  # load apps/api/.env if present
except Exception:  # pragma: no cover - dotenv is optional
    pass


def _truthy(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class LLMConfig:
    enabled: bool
    api_key: str | None
    model: str
    base_url: str
    timeout_sec: float

    @property
    def usable(self) -> bool:
        return self.enabled and bool(self.api_key)


def load_llm_config() -> LLMConfig:
    # Accept either a generic var or the conventional OpenAI one.
    api_key = (
        os.getenv("WAV_ANALYZER_LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or None
    )
    # Enabled by default when a key exists; can be forced off.
    enabled = _truthy(os.getenv("WAV_ANALYZER_LLM_ENABLED"), default=bool(api_key))
    model = os.getenv("WAV_ANALYZER_LLM_MODEL", "gpt-4o-mini")
    base_url = os.getenv(
        "WAV_ANALYZER_LLM_BASE_URL", "https://api.openai.com/v1"
    ).rstrip("/")
    timeout = float(os.getenv("WAV_ANALYZER_LLM_TIMEOUT", "20"))
    return LLMConfig(
        enabled=enabled,
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout_sec=timeout,
    )
