"""Shared CrewAI LLM factory supporting both OpenRouter and OpenAI."""

from __future__ import annotations

import os
from typing import Any

from crewai import LLM
from dotenv import load_dotenv

load_dotenv(override=True)


def build_llm() -> LLM:
    """Create a CrewAI LLM using the provider configured in .env (openrouter or openai)."""
    provider = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "LLM_PROVIDER is set to 'openai', but OPENAI_API_KEY is missing in .env."
            )

        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        kwargs: dict[str, Any] = {
            "model": model_name,
            "api_key": api_key,
            "temperature": temperature,
        }
        base_url = os.getenv("OPENAI_BASE_URL", "").strip()
        if base_url:
            kwargs["base_url"] = base_url
        return LLM(**kwargs)

    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "LLM_PROVIDER is set to 'openrouter', but OPENROUTER_API_KEY is missing in .env."
            )

        raw_model = os.getenv(
            "OPENROUTER_MODEL", "openrouter/deepseek/deepseek-chat"
        ).strip()
        model_name = (
            raw_model
            if raw_model.startswith("openrouter/")
            else f"openrouter/{raw_model}"
        )
        return LLM(
            model=model_name,
            api_key=api_key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            temperature=temperature,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER='{provider}'. Use 'openrouter' or 'openai'."
    )