"""Temporary local stub for Member A's Inquiry Agent."""

from __future__ import annotations

import json


def run_inquiry_agent(question: str, history: list[dict[str, str]], tool) -> str:
    del history
    raw = tool._run(query=question)
    data = json.loads(raw)
    if data.get("status") == "ok":
        sources = ", ".join(data.get("sources", []))
        return f"{data['context']}\n\nSources: {sources}"
    if data.get("status") == "empty":
        return "I could not find verified hotel information for that question."
    return f"Unable to retrieve hotel information ({data.get('code', 'ERROR')}): {data.get('message', '')}"