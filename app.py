"""Gradio entry point, rule-based intent routing, and multi-agent integration."""

from __future__ import annotations

import inspect
import re
from typing import Any

import gradio as gr
from dotenv import load_dotenv

load_dotenv(override=True)

from agents.inquiry_agent import run_inquiry_agent
from agents.ordering_agent import run_ordering_agent
from mcp_client.client import HotelMCPClient

MAX_HISTORY_MESSAGES = 12  # 6 user/assistant pairs

ORDERING_KEYWORDS = (
    "menu",
    "order",
    "room service",
    "room-service",
    "food",
    "dish",
    "dishes",
    "meal",
    "drink",
    "beverage",
    "eat",
    "hungry",
    "deliver to room",
    "sandwich",
    "sandwiches",
    "burger",
    "pasta",
    "salad",
    "soup",
    "steak",
    "coffee",
    "tea",
    "dessert",
    "lobster",
    "pizza",
    "fries",
    "quantity",
)

INQUIRY_KEYWORDS = (
    "pool",
    "swimming",
    "gym",
    "fitness",
    "spa",
    "breakfast",
    "buffet",
    "facility",
    "facilities",
    "amenity",
    "amenities",
    "room type",
    "suite",
    "deluxe",
    "rate",
    "rates",
    "nightly",
    "check-in",
    "check in",
    "checkin",
    "check-out",
    "check out",
    "checkout",
    "airport",
    "ferry",
    "shuttle",
    "transport",
    "parking",
    "wifi",
    "wi-fi",
    "policy",
    "policies",
    "smoking",
    "pet",
    "pets",
    "weather",
    "temperature",
    "forecast",
    "rain",
    "hours",
    "open",
    "close",
    "location",
    "pay",
    "payment",
    "refund",
    "booking",
    "book a room",
    "reservation",
    "door lock",
    "air conditioning",
    "thermostat",
)

INQUIRY_PATTERNS = (
    r"\bdo you have\b",
    r"\bis there\b",
    r"\bare there\b",
    r"\bdoes the hotel\b",
    r"\bwhat time\b",
    r"\bwhen does\b",
    r"\bwhere is\b",
    r"\bhow much\b",
    r"\btell me about\b",
)

CLARIFICATION_REPLY = (
    "I can help with two things in this simulated hotel prototype:\n"
    "1. **Hotel information** (facilities, rooms, rates, breakfast, transport, policies, or local weather).\n"
    "2. **Room-service menu and simulated food orders** (menu lookup and simulated ordering).\n\n"
    "Could you please clarify whether you have a hotel inquiry or want to check the menu / place a room-service order?"
)

_MCP_CLIENT = HotelMCPClient()
_MCP_TOOLS: dict[str, Any] | None = None


def get_mcp_tools() -> dict[str, Any]:
    """Lazily initialize and verify the three CrewAI-compatible MCP tool wrappers."""
    global _MCP_TOOLS
    if _MCP_TOOLS is None:
        _MCP_TOOLS = _MCP_CLIENT.get_crewai_tools(verify_discovery=True)
    return _MCP_TOOLS


def _matches_any_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    """Match keywords on full word boundaries to avoid substring collisions (e.g., 'eat' in 'weather')."""
    return any(re.search(rf"\b{re.escape(kw)}\b", text) for kw in keywords)


def _extract_order_hints(message: str, pending_order: dict[str, Any]) -> dict[str, Any]:
    """Extract minimal non-authoritative hints (room/quantity) for multi-turn state."""
    updated = dict(pending_order)
    room_match = re.search(
        r"\broom\s*(?:#|number|no\.?)?\s*(\d{2,4})\b",
        message,
        re.IGNORECASE,
    )
    if room_match:
        updated["room_number"] = room_match.group(1)

    qty_match = re.search(
        r"\b(?:quantity|qty)\s*[:=]?\s*(\d+)\b",
        message,
        re.IGNORECASE,
    )
    if qty_match:
        updated["quantity"] = int(qty_match.group(1))
    return updated


def route_intent(
    message: str,
    pending_order: dict[str, Any] | None = None,
) -> str:
    """Deterministic rule-based router returning 'inquiry', 'ordering', or 'clarify'."""
    text = (message or "").strip().lower()
    if not text:
        return "clarify"

    has_ordering = _matches_any_keyword(text, ORDERING_KEYWORDS)
    has_inquiry = _matches_any_keyword(text, INQUIRY_KEYWORDS) or any(
        re.search(pattern, text) for pattern in INQUIRY_PATTERNS
    )

    if has_ordering and not has_inquiry:
        return "ordering"
    if has_inquiry and not has_ordering:
        return "inquiry"

    if has_ordering and has_inquiry:
        if _matches_any_keyword(
            text, ("order", "menu", "room service", "room-service")
        ):
            return "ordering"
        return "clarify"

    state = pending_order or {}

    # Follow-up during an active ordering conversation (e.g., "Room 204" or "2 of them")
    if state.get("active"):
        if re.search(r"\b\d+\b", text) or _matches_any_keyword(
            text, ("room", "yes", "confirm", "please", "cancel")
        ):
            return "ordering"

    # Short follow-up after an inquiry (e.g., "When does it close?", "Is it free?")
    if state.get("last_intent") == "inquiry" and re.search(
        r"\b(it|that|they|them|this)\b", text
    ):
        return "inquiry"

    return "clarify"


def handle_chat(
    message: str,
    chat_history: list[dict[str, str]] | None,
    pending_order: dict[str, Any] | None,
) -> tuple[str, list[dict[str, str]], dict[str, Any]]:
    """Process one user turn, route to the proper peer agent, and update minimal state."""
    history = list(chat_history or [])
    state = dict(pending_order or {"active": False, "last_intent": None})
    user_text = (message or "").strip()

    if not user_text:
        return "", history, state

    bounded_history = history[-MAX_HISTORY_MESSAGES:]
    intent = route_intent(user_text, pending_order=state)

    try:
        if intent == "clarify":
            reply = CLARIFICATION_REPLY
        else:
            tools = get_mcp_tools()
            if intent == "inquiry":
                reply = run_inquiry_agent(
                    question=user_text,
                    history=bounded_history,
                    tool=tools["get_hotel_info"],
                )
                state = {"active": False, "last_intent": "inquiry"}
            else:
                state = _extract_order_hints(user_text, state)
                state["active"] = True
                state["last_intent"] = "ordering"
                reply = run_ordering_agent(
                    message=user_text,
                    history=bounded_history,
                    pending_order=state,
                    menu_tool=tools["list_menu_items"],
                    order_tool=tools["place_simulated_order"],
                )
                # Clear active order state only when a simulated order ID is actually created
                if re.search(r"\bORD-[A-Z0-9-]+\b", reply):
                    state = {"active": False, "last_intent": "ordering"}
    except Exception as exc:
        reply = (
            "The assistant could not complete your request due to a local service error "
            f"({type(exc).__name__}). Please verify your `.env` OpenRouter key and MCP server setup."
        )

    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": reply})
    return "", history, state


def build_ui() -> gr.Blocks:
    chatbot_params = inspect.signature(gr.Chatbot.__init__).parameters
    chatbot_kwargs: dict[str, Any] = {"label": "Hotel Assistant", "height": 480}
    if "type" in chatbot_params:
        chatbot_kwargs["type"] = "messages"
    if "latex_delimiters" in chatbot_params:
        chatbot_kwargs["latex_delimiters"] = []

    with gr.Blocks(title="Hotel Service Multi-Agent Assistant") as demo:
        gr.Markdown(
            "# Hotel Service Multi-Agent Assistant (Group 2)\n"
            "**Academic prototype — all guests, prices, and room-service orders (`ORD-`) "
            "are simulated locally.**"
        )

        chatbot = gr.Chatbot(**chatbot_kwargs)
        pending_state = gr.State(value={"active": False, "last_intent": None})

        with gr.Row():
            msg_box = gr.Textbox(
                placeholder="Ask about hotel facilities/weather or order room service...",
                show_label=False,
                scale=5,
            )
            send_btn = gr.Button("Send", variant="primary", scale=1)
            clear_btn = gr.Button("Clear", scale=1)

        gr.Examples(
            examples=[
                ["What are the swimming pool opening hours?"],
                ["What is the weather like right now?"],
                ["Can I see the room-service menu?"],
                ["I would like to order 2 club sandwiches for room 204."],
                ["Can you help me?"],
            ],
            inputs=msg_box,
        )

        send_btn.click(
            handle_chat,
            inputs=[msg_box, chatbot, pending_state],
            outputs=[msg_box, chatbot, pending_state],
        )
        msg_box.submit(
            handle_chat,
            inputs=[msg_box, chatbot, pending_state],
            outputs=[msg_box, chatbot, pending_state],
        )
        clear_btn.click(
            lambda: ("", [], {"active": False, "last_intent": None}),
            outputs=[msg_box, chatbot, pending_state],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch()