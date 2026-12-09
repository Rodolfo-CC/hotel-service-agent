"""Room-service Ordering Agent built with CrewAI and OpenRouter/DeepSeek."""

from __future__ import annotations
from agents.llm_factory import build_llm

import json
import os
import re
from typing import Any

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import BaseTool
from dotenv import load_dotenv

load_dotenv(override=True)


def build_openrouter_llm() -> LLM:
    """Create the shared CrewAI LLM configured for OpenRouter/DeepSeek."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is missing in your .env file.")

    raw_model = os.getenv("OPENROUTER_MODEL", "openrouter/deepseek/deepseek-chat").strip()
    model_name = (
        raw_model if raw_model.startswith("openrouter/") else f"openrouter/{raw_model}"
    )

    return LLM(
        model=model_name,
        api_key=api_key,
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
    )


def _format_history(history: list[dict[str, str]] | None, max_messages: int = 6) -> str:
    if not history:
        return "No previous conversation."
    recent = history[-max_messages:]
    lines = []
    for turn in recent:
        role = str(turn.get("role", "user")).capitalize()
        content = str(turn.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "No previous conversation."


def _clean_agent_output(text: str) -> str:
    """Strip accidental raw JSON or fenced JSON tool-argument prefixes from LLM replies."""
    cleaned = text.strip()
    stripped = re.sub(
        r"^(?:(?:```(?:json)?|json)\s*\n?)?\s*\{.*?\}\s*(?:```)?\s*",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()
    return stripped or cleaned


def build_ordering_agent(menu_tool: BaseTool, order_tool: BaseTool) -> Agent:
    """Build the peer Room-Service Ordering Agent bound strictly to ordering tools."""
    verbose = os.getenv("CREW_VERBOSE", "false").strip().lower() == "true"
    return Agent(
        role="Hotel Room-Service Ordering Specialist",
        goal=(
            "Help guests inspect the room-service menu and place validated simulated "
            "orders strictly through the provided MCP tools."
        ),
        backstory=(
            "You handle room-service menu lookups and simulated food orders for a "
            "coursework hotel assistant prototype. You follow strict operational rules:\n"
            "1. Always call `list_menu_items` to check dish names, exact `item_id` values, "
            "prices, and availability. Never invent dishes, prices, stock, or order IDs.\n"
            "2. Before calling `place_simulated_order`, you MUST have all three fields "
            "explicitly from the guest or conversation history: `room_number`, exact "
            "`item_id`, and a positive integer `quantity`.\n"
            "3. If any required field (room number, dish, or quantity) is missing, DO NOT "
            "guess it and DO NOT submit the order; politely ask the guest for the missing "
            "field(s).\n"
            "4. When a guest attempts an order with all three fields present (even if the "
            "room, item, or quantity might be invalid or unavailable), call "
            "`place_simulated_order` so the Python business service validates it.\n"
            "5. If `place_simulated_order` returns status `SIMULATED`, report the exact "
            "`order_id`, `room_number`, `item_id`, `quantity`, and `total`, and clearly "
            "state that the order is SIMULATED (no real charge or kitchen dispatch).\n"
            "6. If `place_simulated_order` returns status `error`, faithfully report BOTH "
            "the exact error code (e.g., `INVALID_ROOM`, `UNKNOWN_ITEM`, "
            "`UNAVAILABLE_ITEM`, `INVALID_QUANTITY`, `INSUFFICIENT_STOCK`, or "
            "`DATA_ERROR`) and the error message without pretending the order succeeded.\n"
            "7. Politely refuse out-of-scope requests such as real payments, refunds, room "
            "bookings, identity checks, or room-device control.\n"
            "8. Never output raw JSON, tool call payloads, or markdown code blocks in "
            "your final reply to the guest."
        ),
        tools=[menu_tool, order_tool],
        llm=build_llm(),
        allow_delegation=False,
        max_iter=4,
        verbose=verbose,
    )


def run_ordering_agent(
    message: str,
    history: list[dict[str, str]] | None,
    pending_order: dict[str, Any] | None,
    menu_tool: BaseTool,
    order_tool: BaseTool,
) -> str:
    """Execute one sequential CrewAI ordering task for the guest's message."""
    agent = build_ordering_agent(menu_tool=menu_tool, order_tool=order_tool)
    history_text = _format_history(history)
    pending_text = json.dumps(pending_order or {}, ensure_ascii=False)
    verbose = os.getenv("CREW_VERBOSE", "false").strip().lower() == "true"

    task = Task(
        description=(
            f"Recent conversation history:\n{history_text}\n\n"
            f"Pending order state:\n{pending_text}\n\n"
            f"Current guest message:\n{message}\n\n"
            "Instructions:\n"
            "- Use `list_menu_items` whenever checking the menu, confirming prices, "
            "checking availability, or mapping a dish name to its exact `item_id`.\n"
            "- Only call `place_simulated_order` when `room_number`, `item_id`, and "
            "`quantity` are provided.\n"
            "- If any required field is missing, ask clearly for the missing detail(s).\n"
            "- Clearly label any confirmed order as SIMULATED with its exact `order_id` "
            "and `total`.\n"
            "- If the order tool returns an error, explicitly include the exact error "
            "code (such as INVALID_ROOM, UNAVAILABLE_ITEM, UNKNOWN_ITEM, "
            "INVALID_QUANTITY, or INSUFFICIENT_STOCK) in your explanation.\n"
            "- Respond in clean natural English only; do not print raw JSON or code fences."
        ),
        expected_output=(
            "A concise, clean plain-text reply in English (with no raw JSON or code blocks) "
            "showing verified menu info, a request for missing order fields, a clearly "
            "labelled SIMULATED order confirmation with order_id and total, or a faithful "
            "error explanation that explicitly includes the tool error code."
        ),
        agent=agent,
    )

    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=verbose,
    )
    result = crew.kickoff()
    return _clean_agent_output(str(result.raw))