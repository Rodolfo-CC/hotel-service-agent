"""MCP tool definitions and adapters connecting A's RAG and C's business services."""

from __future__ import annotations

import asyncio
import os
import re
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP

from rag.retrieve import retrieve_hotel_context
from services.order_service import (
    list_available_menu_items,
    place_simulated_order as service_place_simulated_order,
)
from services.weather import get_weather

WEATHER_KEYWORDS = (
    "weather",
    "temperature",
    "forecast",
    "rain",
    "raining",
    "sunny",
    "humidity",
    "wind",
    "climate",
)


def _is_weather_query(query: str) -> bool:
    lowered = query.lower()
    return any(re.search(r"\b" + keyword + r"\b", lowered) for keyword in WEATHER_KEYWORDS)


def _format_weather_context(weather_data: dict[str, Any]) -> str:
    location = weather_data.get("location", os.getenv("HOTEL_LOCATION", "Macao"))
    temp = weather_data.get("temperature_c")
    condition = weather_data.get("condition", "Unknown conditions")
    wind = weather_data.get("wind_kph")
    parts = [f"Live weather in {location}: {condition}"]
    if temp is not None:
        parts.append(f"temperature {temp}°C")
    if wind is not None:
        parts.append(f"wind {wind} km/h")
    return ", ".join(parts) + "."


def _adapt_passages(rag_result: dict[str, Any]) -> tuple[str, list[str]]:
    passages = rag_result.get("passages", []) if isinstance(rag_result, dict) else []
    texts: list[str] = []
    sources: list[str] = []

    for item in passages:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        source = str(item.get("source", "")).strip()
        if text:
            texts.append(f"[{source}] {text}" if source else text)
        if source and source not in sources:
            sources.append(source)

    return "\n\n".join(texts), sources


def get_hotel_info_handler(
    query: str,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Retrieve hotel evidence through RAG and optionally delegate weather internally."""
    del history  # Reserved if query rewriting is wired inside retrieval later.

    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return {
            "status": "error",
            "code": "INVALID_QUERY",
            "message": "A non-empty hotel inquiry query is required.",
        }

    context_blocks: list[str] = []
    sources: list[str] = []
    weather_error: dict[str, Any] | None = None

    # 1. Optional internal weather delegation (never a separate MCP tool)
    if _is_weather_query(cleaned_query):
        location = os.getenv("HOTEL_LOCATION", "Macao")
        try:
            weather_result = get_weather(location)
            if isinstance(weather_result, dict) and weather_result.get("status") == "ok":
                context_blocks.append(_format_weather_context(weather_result))
                weather_source = str(weather_result.get("source", "Open-Meteo")).strip()
                if weather_source and weather_source not in sources:
                    sources.append(weather_source)
            elif isinstance(weather_result, dict):
                weather_error = {
                    "status": "error",
                    "code": str(weather_result.get("code", "WEATHER_UNAVAILABLE")),
                    "message": str(
                        weather_result.get(
                            "message",
                            "Live weather is currently unavailable.",
                        )
                    ),
                }
        except Exception as exc:
            print(f"[mcp_server.tools] weather error: {exc}", file=sys.stderr)
            weather_error = {
                "status": "error",
                "code": "WEATHER_UNAVAILABLE",
                "message": "Live weather is currently unavailable.",
            }

    # 2. Hotel knowledge retrieval via Member A's retriever
    try:
        rag_result = retrieve_hotel_context(cleaned_query, top_k=3)
        if isinstance(rag_result, dict) and rag_result.get("status") == "ok":
            rag_context, rag_sources = _adapt_passages(rag_result)
            if rag_context:
                context_blocks.append(rag_context)
            for src in rag_sources:
                if src not in sources:
                    sources.append(src)
    except Exception as exc:
        print(f"[mcp_server.tools] retrieval error: {type(exc).__name__}", file=sys.stderr)
        if not context_blocks:
            return {
                "status": "error",
                "code": "RETRIEVAL_ERROR",
                "message": "Unable to retrieve hotel information right now.",
            }

    if context_blocks:
        return {
            "status": "ok",
            "context": "\n\n".join(context_blocks),
            "sources": sources,
        }

    if weather_error is not None:
        return weather_error

    return {
        "status": "empty",
        "context": "",
        "sources": [],
    }


def list_menu_items_handler() -> dict[str, Any]:
    """Read the simulated room-service menu from Member C's order service."""
    try:
        result = list_available_menu_items()
        if isinstance(result, dict):
            if result.get("status") == "error":
                return {
                    "status": "error",
                    "code": str(result.get("code", "DATA_ERROR")),
                    "message": str(result.get("message", "Unable to load menu.")),
                }
            raw_items = result.get("items", [])
        elif isinstance(result, list):
            raw_items = result
        else:
            return {
                "status": "error",
                "code": "DATA_ERROR",
                "message": "Menu service returned an unexpected format.",
            }

        normalized_items = [
            {
                "item_id": item["item_id"],
                "name": item["name"],
                "price": item["price"],
                "available": bool(item["available"]),
            }
            for item in raw_items
            if isinstance(item, dict) and "item_id" in item
        ]
        return {"status": "ok", "items": normalized_items}
    except Exception as exc:
        print(f"[mcp_server.tools] menu error: {exc}", file=sys.stderr)
        return {
            "status": "error",
            "code": "DATA_ERROR",
            "message": "Unable to load the room-service menu right now.",
        }


def place_simulated_order_handler(
    room_number: str,
    item_id: str,
    quantity: int,
) -> dict[str, Any]:
    """Delegate order validation and simulated persistence strictly to Member C."""
    try:
        result = service_place_simulated_order(
            room_number=str(room_number).strip(),
            item_id=str(item_id).strip(),
            quantity=quantity,
        )
        if not isinstance(result, dict) or "status" not in result:
            return {
                "status": "error",
                "code": "DATA_ERROR",
                "message": "Order service returned an unexpected response.",
            }
        return result
    except Exception as exc:
        print(f"[mcp_server.tools] order error: {exc}", file=sys.stderr)
        return {
            "status": "error",
            "code": "DATA_ERROR",
            "message": "Unable to process the simulated order right now.",
        }


def register_tools(mcp: FastMCP) -> None:
    """Register exactly the three agreed MCP tools on the FastMCP instance."""

    @mcp.tool(name="get_hotel_info")
    async def get_hotel_info(query: str) -> dict[str, Any]:
        """Retrieve verified hotel information (facilities, rooms, breakfast, transport, policies, or weather when available)."""
        # Chroma and the synchronous HTTP client must not block MCP's event loop.
        return await asyncio.to_thread(get_hotel_info_handler, query=query)

    @mcp.tool(name="list_menu_items")
    def list_menu_items() -> dict[str, Any]:
        """List all room-service menu items with item_id, name, price, and availability."""
        return list_menu_items_handler()

    @mcp.tool(name="place_simulated_order")
    def place_simulated_order(
        room_number: str,
        item_id: str,
        quantity: int,
    ) -> dict[str, Any]:
        """Validate and place a simulated room-service order for a whitelisted room, known available item, and positive integer quantity."""
        return place_simulated_order_handler(
            room_number=room_number,
            item_id=item_id,
            quantity=quantity,
        )
