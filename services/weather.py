"""Live weather lookup for the hotel assistant (Member C).

Uses the Open-Meteo forecast API through the Python standard library only, so
no extra dependency is required. Known hotel locations are resolved through a
built-in coordinate table; anything else falls back to the Open-Meteo
geocoding endpoint once, and unsupported names produce UNSUPPORTED_LOCATION.

Contract (README -> "Agreed Backend Integration Signatures")
------------------------------------------------------------
``get_weather(location)`` returns either
``{"status": "ok", "location", "temperature_c", "condition", "wind_kph", "source"}``
or ``{"status": "error", "code", "message"}`` with one of:
UNSUPPORTED_LOCATION, WEATHER_UNAVAILABLE, TIMEOUT_ERROR.

Weather stays optional: a failure here must never crash the MCP server or
block ordering, so every failure mode is reported as a structured error dict.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

REQUEST_TIMEOUT_SECONDS = 5
SOURCE_NAME = "Open-Meteo"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

# Built-in coordinates for the demo area (latitude, longitude, display name).
_KNOWN_LOCATIONS: dict[str, tuple[float, float, str]] = {
    "macao": (22.1987, 113.5439, "Macao"),
    "macau": (22.1987, 113.5439, "Macao"),
    "hong kong": (22.3193, 114.1694, "Hong Kong"),
    "zhuhai": (22.2710, 113.5767, "Zhuhai"),
    "shenzhen": (22.5431, 114.0579, "Shenzhen"),
    "guangzhou": (23.1291, 113.2644, "Guangzhou"),
}

# Simplified WMO weather interpretation codes -> human-readable condition.
_WMO_CONDITIONS: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def _error(code: str, message: str) -> dict[str, Any]:
    return {"status": "error", "code": code, "message": message}


def _fetch_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    """GET JSON with a hard timeout. Raises _Timeout / _Unavailable on failure."""
    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(full_url, headers={"User-Agent": "hotel-service-agent/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (socket.timeout, TimeoutError) as exc:
        raise _Timeout(str(exc)) from exc
    except urllib.error.URLError as exc:
        if isinstance(getattr(exc, "reason", None), (socket.timeout, TimeoutError)):
            raise _Timeout(str(exc.reason)) from exc
        raise _Unavailable(str(exc)) from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _Unavailable(f"Invalid response payload: {exc}") from exc
    if not isinstance(payload, dict):
        raise _Unavailable("Unexpected response payload.")
    return payload


class _Timeout(Exception):
    """The remote API did not answer in time."""


class _Unavailable(Exception):
    """The remote API failed or returned unusable data."""


def _resolve_location(location: str) -> tuple[float, float, str]:
    """Resolve a location name to (latitude, longitude, display name)."""
    key = (location or "").strip().lower()
    if not key:
        raise _Unsupported("A location name is required.")
    if key in _KNOWN_LOCATIONS:
        return _KNOWN_LOCATIONS[key]

    try:
        payload = _fetch_json(
            GEOCODING_URL,
            {"name": key, "count": 1, "language": "en", "format": "json"},
        )
    except (_Timeout, _Unavailable):
        raise
    results = payload.get("results")
    if not results:
        raise _Unsupported(f"Location '{location}' is not supported.")
    first = results[0]
    try:
        latitude = float(first["latitude"])
        longitude = float(first["longitude"])
    except (KeyError, TypeError, ValueError) as exc:
        raise _Unsupported(f"Location '{location}' could not be resolved.") from exc
    display = str(first.get("name") or location).strip() or str(location)
    return latitude, longitude, display


class _Unsupported(Exception):
    """The requested location is unknown."""


def get_weather(location: str = "Macao") -> dict[str, Any]:
    """Look up the current weather for a location. Never raises."""
    try:
        latitude, longitude, display = _resolve_location(location)
    except _Unsupported as exc:
        return _error("UNSUPPORTED_LOCATION", str(exc))
    except _Timeout:
        return _error(
            "TIMEOUT_ERROR",
            "The weather service did not respond in time; please try again later.",
        )
    except _Unavailable as exc:
        return _error(
            "WEATHER_UNAVAILABLE",
            f"Live weather is currently unavailable ({exc}).",
        )

    try:
        payload = _fetch_json(
            FORECAST_URL,
            {
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
        )
    except _Timeout:
        return _error(
            "TIMEOUT_ERROR",
            "The weather service did not respond in time; please try again later.",
        )
    except _Unavailable as exc:
        return _error(
            "WEATHER_UNAVAILABLE",
            f"Live weather is currently unavailable ({exc}).",
        )

    current = payload.get("current")
    if not isinstance(current, dict):
        return _error(
            "WEATHER_UNAVAILABLE",
            "The weather service returned an incomplete response.",
        )

    weather_code = current.get("weather_code")
    try:
        condition = _WMO_CONDITIONS.get(int(weather_code), f"Weather code {weather_code}")
    except (TypeError, ValueError):
        condition = "Unknown conditions"

    return {
        "status": "ok",
        "location": display,
        "temperature_c": current.get("temperature_2m"),
        "condition": condition,
        "wind_kph": current.get("wind_speed_10m"),
        "source": SOURCE_NAME,
    }


if __name__ == "__main__":
    # Quick manual smoke check: python -m services.weather
    print(json.dumps(get_weather("Macao"), indent=2))
    print(json.dumps(get_weather("Atlantis-Prime-9"), indent=2))
