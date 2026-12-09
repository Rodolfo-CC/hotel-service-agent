"""Dependency-free presentation Web UI for the hotel service prototype.

Run with ``python web_ui.py`` and open http://127.0.0.1:8765.
The page reuses the same deterministic services as the MCP tools. The original
CrewAI/Gradio application in app.py remains unchanged.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from rag.retrieve import retrieve_hotel_context
from services import order_service
from services.weather import get_weather

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
ORDER_LOCK = threading.Lock()
MAX_BODY_BYTES = 64 * 1024

ORDER_WORDS = ("order", "room service", "room-service", "menu", "food", "hungry")
WEATHER_WORDS = ("weather", "temperature", "forecast", "rain", "wind", "sunny")

ITEM_ALIASES = {
    "club_sandwich": ("club sandwich", "club sandwiches", "sandwich", "sandwiches"),
    "caesar_salad": ("caesar salad", "caesar salads", "salad"),
    "lobster_pasta": ("lobster pasta", "pasta"),
    "tomato_soup": ("tomato soup", "soup"),
    "grilled_salmon": ("grilled salmon", "salmon"),
    "margherita_pizza": ("margherita pizza", "pizza"),
    "tiramisu": ("tiramisu", "dessert"),
    "sparkling_water": ("sparkling water", "water"),
}


def menu_payload() -> dict[str, Any]:
    """Return menu items with derived stock and the current simulated orders."""
    menu = order_service.load_menu()
    orders = order_service.load_orders().get("orders", [])
    items = []
    for item in menu.get("items", []):
        item_id = str(item["item_id"])
        stock = order_service.get_current_stock(item_id, menu=menu, orders={"orders": orders})
        items.append(
            {
                "item_id": item_id,
                "name": item.get("name", item_id),
                "price": float(item.get("price", 0)),
                "stock": stock,
                "initial_stock": int(item.get("stock", 0)),
                "available": bool(item.get("available", False)) and stock > 0,
            }
        )
    return {"status": "ok", "items": items, "orders": list(reversed(orders))}


def _extract_order(message: str) -> tuple[str | None, str | None, int]:
    text = message.lower().strip()
    room_match = re.search(r"\broom\s*(?:#|number|no\.?)?\s*(\d{2,4})\b", text)
    room = room_match.group(1) if room_match else None

    item_id = next(
        (key for key, aliases in ITEM_ALIASES.items() if any(alias in text for alias in aliases)),
        None,
    )

    quantity = 1
    if item_id:
        aliases = "|".join(re.escape(alias) for alias in ITEM_ALIASES[item_id])
        quantity_match = re.search(rf"\b(\d+)\s*(?:x\s*)?(?:{aliases})\b", text)
        if quantity_match:
            quantity = int(quantity_match.group(1))
    explicit_quantity = re.search(r"\b(?:quantity|qty)\s*[:=]?\s*(\d+)\b", text)
    if explicit_quantity:
        quantity = int(explicit_quantity.group(1))
    return room, item_id, quantity


def _menu_reply(payload: dict[str, Any]) -> str:
    lines = ["Here is the simulated room-service menu:", ""]
    for item in payload["items"]:
        availability = f"{item['stock']} in stock" if item["available"] else "currently unavailable"
        lines.append(f"• {item['name']} — ${item['price']:.2f} ({availability})")
    lines.extend(["", "You can order in the chat or use the Room Service page."])
    return "\n".join(lines)


def _inquiry_reply(message: str) -> dict[str, Any]:
    lowered = message.lower()
    if any(word in lowered for word in WEATHER_WORDS):
        result = get_weather("Macao")
        if result.get("status") == "ok":
            reply = (
                f"Current weather in {result['location']}: {result['condition']}, "
                f"{result['temperature_c']}°C, with wind at {result['wind_kph']} km/h."
            )
            return {"reply": reply, "intent": "inquiry", "sources": [result["source"]]}
        return {
            "reply": result.get("message", "Live weather is currently unavailable."),
            "intent": "inquiry",
            "sources": [],
            "error": result,
        }

    canonical = message
    if any(word in lowered for word in ("check-in", "check in", "check-out", "check out", "smoking", "pet")):
        canonical = "hotel policy check-in check-out non-smoking"
    elif any(word in lowered for word in ("airport", "ferry", "shuttle", "transport", "parking")):
        canonical = "transport airport ferry shuttle"
    elif any(word in lowered for word in ("room type", "suite", "deluxe", "rate", "nightly")):
        canonical = "room rates deluxe suite"
    elif "fitness" in lowered:
        canonical = "gym fitness center"
    elif "swimming" in lowered:
        canonical = "swimming pool opening hours"

    result = retrieve_hotel_context(canonical, top_k=3)
    passages = result.get("passages", []) if result.get("status") == "ok" else []
    if not passages:
        return {
            "reply": (
                "I could not find that in the current hotel guide. "
                "Please ask about facilities, breakfast, room rates, transport, or hotel policies."
            ),
            "intent": "inquiry",
            "sources": [],
        }
    return {
        "reply": "\n\n".join(str(passage["text"]) for passage in passages),
        "intent": "inquiry",
        "sources": sorted({str(passage["source"]) for passage in passages}),
    }


def chat(message: str) -> dict[str, Any]:
    text = message.strip()
    if not text:
        return {"reply": "Please enter a question or room-service request.", "intent": "clarify"}

    lowered = text.lower()
    looks_like_order = any(word in lowered for word in ORDER_WORDS)
    room, item_id, quantity = _extract_order(text)

    if item_id and (looks_like_order or room):
        if not room:
            return {
                "reply": "Which room should this simulated order be delivered to?",
                "intent": "ordering",
            }
        with ORDER_LOCK:
            result = order_service.place_simulated_order(room, item_id, quantity)
            payload = menu_payload()
        if result.get("status") == "SIMULATED":
            item_name = next(item["name"] for item in payload["items"] if item["item_id"] == item_id)
            reply = (
                f"Order {result['order_id']} is confirmed as SIMULATED.\n\n"
                f"Room {room} · {quantity} × {item_name}\n"
                f"Total: ${result['total']:.2f}\n\n"
                "The order has been written locally and the stock has been updated."
            )
        else:
            reply = f"The order was rejected: {result.get('message', 'Unknown error')}"
        return {
            "reply": reply,
            "intent": "ordering",
            "result": result,
            "menu": payload,
        }

    if "menu" in lowered and not any(word in lowered for word in ("pool", "breakfast")):
        payload = menu_payload()
        return {"reply": _menu_reply(payload), "intent": "ordering", "menu": payload}

    if looks_like_order:
        return {
            "reply": (
                "Please tell me the menu item and room number, for example: "
                "“Order 2 club sandwiches for room 204.”"
            ),
            "intent": "ordering",
        }

    inquiry_words = (
        "pool", "swimming", "gym", "fitness", "spa", "breakfast", "facility",
        "room type", "suite", "deluxe", "rate", "check", "airport", "ferry",
        "shuttle", "transport", "policy", "smoking", "pet", "weather", "temperature",
        "forecast", "rain", "wind", "where", "when", "what time", "hours", "open",
    )
    if any(word in lowered for word in inquiry_words):
        return _inquiry_reply(text)

    return {
        "reply": (
            "I can help with hotel information and simulated room service. "
            "Try “What are the pool hours?” or “Order 2 club sandwiches for room 204.”"
        ),
        "intent": "clarify",
    }


class HotelUIHandler(BaseHTTPRequestHandler):
    server_version = "HotelUI/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[web-ui] {self.address_string()} {fmt % args}")

    def _json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError("Invalid request size")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON object required")
        return payload

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        path = urlsplit(self.path).path
        if path == "/api/bootstrap":
            payload = menu_payload()
            payload["rooms"] = sorted(order_service.load_rooms())
            self._json(payload)
            return
        if path == "/api/orders":
            self._json(menu_payload())
            return
        self._static(path)

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        path = urlsplit(self.path).path
        try:
            payload = self._read_json()
            if path == "/api/chat":
                self._json(chat(str(payload.get("message", ""))))
                return
            if path == "/api/order":
                with ORDER_LOCK:
                    result = order_service.place_simulated_order(
                        str(payload.get("room_number", "")),
                        str(payload.get("item_id", "")),
                        payload.get("quantity"),
                    )
                    state = menu_payload()
                self._json({"result": result, "menu": state})
                return
            if path == "/api/reset":
                with ORDER_LOCK:
                    order_service.reset_orders()
                    state = menu_payload()
                self._json({"status": "ok", "menu": state})
                return
            self._json({"error": "Not found"}, 404)
        except (ValueError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _static(self, path: str) -> None:
        relative = "index.html" if path in ("", "/") else unquote(path).lstrip("/")
        if relative not in ("index.html", "styles.css", "app.js"):
            self.send_error(404)
            return
        file_path = WEB_DIR / relative
        if not file_path.is_file():
            self.send_error(404)
            return
        body = file_path.read_bytes()
        content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hotel Service presentation Web UI")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), HotelUIHandler)
    print(f"Hotel Service Web UI: http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
