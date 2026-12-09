"""Temporary local stub for Member A's RAG retriever."""

from __future__ import annotations

SAMPLE_PASSAGES = {
    "pool": ("The outdoor swimming pool is open daily from 07:00 to 21:00 on Level 5.", "facilities.txt"),
    "breakfast": ("Buffet breakfast is served from 06:30 to 10:30 at Bambu Restaurant on Level 1.", "breakfast.txt"),
    "gym": ("The fitness center is open 24 hours with guest keycard access.", "facilities.txt"),
    "transport": ("Complimentary airport and ferry shuttle buses depart every 30 minutes from the main lobby.", "transport.txt"),
    "room": ("Deluxe King starts at $180/night, Deluxe Twin at $190/night, and Executive Suite at $320/night.", "rooms.txt"),
    "policy": ("Check-in begins at 15:00 and check-out is at 11:00. All guest rooms are non-smoking.", "policies.txt"),
}


def retrieve_hotel_context(query: str, top_k: int = 3) -> dict:
    lowered = query.lower()
    matches = []
    for key, (text, source) in SAMPLE_PASSAGES.items():
        if key in lowered:
            matches.append({"text": text, "source": source})
    if not matches:
        return {"status": "empty", "passages": []}
    return {"status": "ok", "passages": matches[:top_k]}