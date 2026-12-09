"""Temporary local stub for Member C's deterministic order service."""

from __future__ import annotations

VALID_ROOMS = {"101", "102", "204", "305", "501"}
MENU = {
    "club_sandwich": {"item_id": "club_sandwich", "name": "Club Sandwich", "price": 18.0, "available": True, "stock": 5},
    "caesar_salad": {"item_id": "caesar_salad", "name": "Caesar Salad", "price": 14.0, "available": True, "stock": 4},
    "lobster_pasta": {"item_id": "lobster_pasta", "name": "Lobster Pasta", "price": 36.0, "available": False, "stock": 0},
}
_ORDER_SEQ = 1000


def list_available_menu_items() -> dict:
    items = [
        {
            "item_id": item["item_id"],
            "name": item["name"],
            "price": item["price"],
            "available": item["available"],
        }
        for item in MENU.values()
    ]
    return {"status": "ok", "items": items}


def place_simulated_order(room_number: str, item_id: str, quantity: int) -> dict:
    global _ORDER_SEQ
    if str(room_number) not in VALID_ROOMS:
        return {"status": "error", "code": "INVALID_ROOM", "message": f"Room '{room_number}' is not in the valid room list."}
    if item_id not in MENU:
        return {"status": "error", "code": "UNKNOWN_ITEM", "message": f"Item '{item_id}' does not exist on the menu."}
    item = MENU[item_id]
    if not item["available"]:
        return {"status": "error", "code": "UNAVAILABLE_ITEM", "message": f"Item '{item['name']}' is currently unavailable."}
    if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity < 1:
        return {"status": "error", "code": "INVALID_QUANTITY", "message": "Quantity must be a positive integer."}
    if quantity > item["stock"]:
        return {"status": "error", "code": "INSUFFICIENT_STOCK", "message": f"Only {item['stock']} unit(s) available."}

    item["stock"] -= quantity
    _ORDER_SEQ += 1
    return {
        "status": "SIMULATED",
        "order_id": f"ORD-{_ORDER_SEQ}",
        "room_number": str(room_number),
        "item_id": item_id,
        "quantity": quantity,
        "total": round(item["price"] * quantity, 2),
    }