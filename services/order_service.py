"""Deterministic simulated order service backed by JSON data files (Member C).

Data model
----------
- ``data/menu.json``  : static menu baseline (item_id, name, price, available,
  initial stock). Never mutated at runtime.
- ``data/rooms.json`` : static room whitelist. No real guest data.
- ``data/orders.json``: the ONLY runtime-mutable state. Every simulated order
  is appended here. The current stock of an item is its menu baseline stock
  minus the quantities already ordered, so resetting the demo/test baseline
  simply means resetting ``orders.json``.

Contracts (README -> "Agreed Backend Integration Signatures")
-------------------------------------------------------------
- ``list_available_menu_items()`` -> ``{"status": "ok", "items": [...]}``
- ``place_simulated_order(room_number, item_id, quantity)`` ->
  ``{"status": "SIMULATED", ...}`` on success, otherwise
  ``{"status": "error", "code", "message"}`` with one of:
  INVALID_ROOM, UNKNOWN_ITEM, UNAVAILABLE_ITEM, INVALID_QUANTITY,
  INSUFFICIENT_STOCK, DATA_ERROR.

A rejected order leaves no side effects: orders.json is not touched and the
derived stock does not change.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MENU_PATH = DATA_DIR / "menu.json"
ROOMS_PATH = DATA_DIR / "rooms.json"
ORDERS_PATH = DATA_DIR / "orders.json"

ORDER_ID_PREFIX = "ORD-"
_ORDER_ID_START = 1001


class DataFileError(RuntimeError):
    """Raised when a JSON data file is missing or corrupted."""


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError as exc:
        raise DataFileError(f"Data file not found: {path.name}") from exc
    except json.JSONDecodeError as exc:
        raise DataFileError(f"Data file {path.name} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise DataFileError(f"Data file {path.name} must contain a JSON object.")
    return data


def load_menu() -> dict[str, Any]:
    """Load the static menu baseline. Raises DataFileError on failure."""
    data = _read_json(MENU_PATH)
    items = data.get("items")
    if not isinstance(items, list):
        raise DataFileError("menu.json must contain an 'items' list.")
    return data


def load_rooms() -> set[str]:
    """Load the room whitelist as a set of strings. Raises DataFileError."""
    data = _read_json(ROOMS_PATH)
    rooms = data.get("rooms")
    if not isinstance(rooms, list):
        raise DataFileError("rooms.json must contain a 'rooms' list.")
    return {str(room) for room in rooms}


def load_orders() -> dict[str, Any]:
    """Load persisted orders. A missing orders.json means no orders yet."""
    if not ORDERS_PATH.exists():
        return {"orders": []}
    data = _read_json(ORDERS_PATH)
    orders = data.get("orders")
    if not isinstance(orders, list):
        raise DataFileError("orders.json must contain an 'orders' list.")
    return data


def _save_orders(data: dict[str, Any]) -> None:
    """Persist orders atomically (write temp file, then replace)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix="orders_", suffix=".tmp", dir=str(DATA_DIR)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp_name, ORDERS_PATH)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def reset_orders() -> None:
    """Restore the orders baseline (empty). Used by demos and the test runner."""
    _save_orders({"orders": []})


# ---------------------------------------------------------------------------
# Derived state
# ---------------------------------------------------------------------------

def _menu_index(menu: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item["item_id"]): item
        for item in menu.get("items", [])
        if isinstance(item, dict) and "item_id" in item
    }


def get_current_stock(
    item_id: str,
    menu: dict[str, Any] | None = None,
    orders: dict[str, Any] | None = None,
) -> int:
    """Current stock = menu baseline stock minus quantities already ordered."""
    menu = menu if menu is not None else load_menu()
    orders = orders if orders is not None else load_orders()
    item = _menu_index(menu).get(str(item_id))
    if item is None:
        return 0
    baseline = int(item.get("stock", 0))
    ordered = sum(
        int(order.get("quantity", 0))
        for order in orders.get("orders", [])
        if isinstance(order, dict) and str(order.get("item_id")) == str(item_id)
    )
    return max(baseline - ordered, 0)


def _next_order_id(orders: dict[str, Any]) -> str:
    highest = _ORDER_ID_START - 1
    pattern = re.compile(rf"^{re.escape(ORDER_ID_PREFIX)}(\d+)$")
    for order in orders.get("orders", []):
        if not isinstance(order, dict):
            continue
        match = pattern.match(str(order.get("order_id", "")))
        if match:
            highest = max(highest, int(match.group(1)))
    return f"{ORDER_ID_PREFIX}{highest + 1}"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_order(
    room_number: str,
    item_id: str,
    quantity: Any,
    menu: dict[str, Any] | None = None,
    rooms: set[str] | None = None,
    orders: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Validate an order against the whitelists and derived stock.

    Returns None when the order is valid, otherwise an error dict with one of
    the agreed codes. Never mutates any state.
    """
    menu = menu if menu is not None else load_menu()
    rooms = rooms if rooms is not None else load_rooms()
    orders = orders if orders is not None else load_orders()

    room = str(room_number).strip()
    item_key = str(item_id).strip()

    if room not in rooms:
        return {
            "status": "error",
            "code": "INVALID_ROOM",
            "message": f"Room '{room}' is not in the valid room list.",
        }

    item = _menu_index(menu).get(item_key)
    if item is None:
        return {
            "status": "error",
            "code": "UNKNOWN_ITEM",
            "message": f"Item '{item_key}' does not exist on the menu.",
        }

    if not bool(item.get("available", False)):
        return {
            "status": "error",
            "code": "UNAVAILABLE_ITEM",
            "message": f"Item '{item.get('name', item_key)}' is currently unavailable.",
        }

    if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity < 1:
        return {
            "status": "error",
            "code": "INVALID_QUANTITY",
            "message": "Quantity must be a positive integer.",
        }

    stock = get_current_stock(item_key, menu=menu, orders=orders)
    if quantity > stock:
        return {
            "status": "error",
            "code": "INSUFFICIENT_STOCK",
            "message": f"Only {stock} unit(s) of '{item.get('name', item_key)}' available.",
        }

    return None


# ---------------------------------------------------------------------------
# Public service API (agreed signatures — do not rename)
# ---------------------------------------------------------------------------

def list_available_menu_items() -> dict[str, Any]:
    """Return the menu with runtime availability (stock derived from orders)."""
    try:
        menu = load_menu()
        orders = load_orders()
    except DataFileError as exc:
        return {"status": "error", "code": "DATA_ERROR", "message": str(exc)}

    items: list[dict[str, Any]] = []
    for item in menu.get("items", []):
        if not isinstance(item, dict) or "item_id" not in item:
            continue
        item_id = str(item["item_id"])
        currently_available = bool(item.get("available", False)) and (
            get_current_stock(item_id, menu=menu, orders=orders) > 0
        )
        items.append(
            {
                "item_id": item_id,
                "name": item.get("name", item_id),
                "price": item.get("price"),
                "available": currently_available,
            }
        )
    return {"status": "ok", "items": items}


def place_simulated_order(room_number: str, item_id: str, quantity: int) -> dict[str, Any]:
    """Validate and persist one simulated order. Rejections have no side effects."""
    try:
        menu = load_menu()
        rooms = load_rooms()
        orders = load_orders()
    except DataFileError as exc:
        return {"status": "error", "code": "DATA_ERROR", "message": str(exc)}

    room = str(room_number).strip()
    item_key = str(item_id).strip()

    error = validate_order(room, item_key, quantity, menu=menu, rooms=rooms, orders=orders)
    if error is not None:
        return error

    item = _menu_index(menu)[item_key]
    price = float(item.get("price", 0.0))
    record = {
        "order_id": _next_order_id(orders),
        "room_number": room,
        "item_id": item_key,
        "quantity": quantity,
        "unit_price": price,
        "total": round(price * quantity, 2),
        "status": "SIMULATED",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    orders.setdefault("orders", []).append(record)
    try:
        _save_orders(orders)
    except OSError as exc:
        return {
            "status": "error",
            "code": "DATA_ERROR",
            "message": f"Unable to persist the simulated order: {exc}",
        }

    return {
        "status": "SIMULATED",
        "order_id": record["order_id"],
        "room_number": room,
        "item_id": item_key,
        "quantity": quantity,
        "total": record["total"],
    }


if __name__ == "__main__":
    # Quick manual smoke check: python -m services.order_service
    print(json.dumps(list_available_menu_items(), indent=2))
    print(json.dumps(place_simulated_order("204", "club_sandwich", 1), indent=2))
    print(json.dumps(place_simulated_order("999", "club_sandwich", 1), indent=2))
    reset_orders()
    print("orders.json reset to empty baseline.")
