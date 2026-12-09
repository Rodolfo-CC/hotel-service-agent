"""Temporary local stub for Member C's weather service."""

from __future__ import annotations


def get_weather(location: str = "Macao") -> dict:
    return {
        "status": "ok",
        "location": location,
        "temperature_c": 24.5,
        "condition": "Partly cloudy",
        "wind_kph": 12.0,
        "source": "Open-Meteo",
    }