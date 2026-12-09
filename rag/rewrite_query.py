"""Rewrite follow-up questions using the bounded conversation history."""
from __future__ import annotations
import os
from openai import OpenAI


def rewrite_query(question, history=None):
    original = (question or "").strip()
    if not original or not history:
        return original
    provider = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        base_url = os.getenv("OPENAI_BASE_URL") or None
    elif provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        model = os.getenv("OPENROUTER_MODEL", "openrouter/deepseek/deepseek-chat").removeprefix("openrouter/")
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    else:
        return original
    if not api_key:
        return original
    recent = [{"role": str(x.get("role", "user")), "content": str(x.get("content", ""))[:1000]}
              for x in history[-6:] if isinstance(x, dict)]
    try:
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=15.0, max_retries=0)
        response = client.chat.completions.create(model=model, temperature=0, messages=[
            {"role": "system", "content": "Rewrite the current hotel question as one short standalone search query using the history only to resolve references. Preserve its meaning. Never invent hotel facts. Return only the query."},
            {"role": "user", "content": f"History: {recent}\nCurrent question: {original}"},
        ])
        rewritten = (response.choices[0].message.content or "").strip().strip('"')
        return rewritten if rewritten and len(rewritten) <= 500 else original
    except Exception:
        return original
