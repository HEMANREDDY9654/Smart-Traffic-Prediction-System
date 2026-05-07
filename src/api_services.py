"""
API Services for the Smart Traffic Prediction System — Ultimate Version.
Integrates with OpenWeatherMap for live weather data.
Includes a traffic API stub with documentation for Google Maps integration.
"""

import requests
import os
from datetime import datetime


# ── OpenWeatherMap Integration ─────────────────────────────────────────

OPENWEATHER_BASE = "https://api.openweathermap.org/data/2.5/weather"

# Weather condition mapping: OWM descriptions → our categories
OWM_WEATHER_MAP = {
    "clear sky": "Clear",
    "few clouds": "Clear",
    "scattered clouds": "Cloudy",
    "broken clouds": "Cloudy",
    "overcast clouds": "Cloudy",
    "mist": "Fog",
    "haze": "Fog",
    "fog": "Fog",
    "smoke": "Fog",
    "light rain": "Rain",
    "moderate rain": "Rain",
    "heavy intensity rain": "Rain",
    "drizzle": "Rain",
    "thunderstorm": "Rain",
    "light snow": "Snow",
    "snow": "Snow",
    "heavy snow": "Snow",
    "sleet": "Snow",
}


def get_api_key():
    """Get OpenWeatherMap API key from environment or .env file."""
    key = os.environ.get("OPENWEATHER_API_KEY", "")
    if not key:
        env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
        if os.path.exists(env_path):
            with open(env_path) as f:
                for line in f:
                    if line.startswith("OPENWEATHER_API_KEY="):
                        key = line.strip().split("=", 1)[1].strip('"').strip("'")
    return key


def fetch_live_weather(lat=40.7128, lng=-74.0060):
    """
    Fetch current weather from OpenWeatherMap.

    Parameters
    ----------
    lat : float — latitude
    lng : float — longitude

    Returns
    -------
    dict with keys: weather, temperature, description, humidity, wind_speed, source
    Returns None if API call fails.
    """
    api_key = get_api_key()
    if not api_key:
        return None

    try:
        params = {
            "lat": lat,
            "lon": lng,
            "appid": api_key,
            "units": "imperial",  # Fahrenheit
        }
        resp = requests.get(OPENWEATHER_BASE, params=params, timeout=5)
        resp.raise_for_status()
        data = resp.json()

        description = data["weather"][0]["description"].lower()
        mapped_weather = OWM_WEATHER_MAP.get(description, "Clear")

        return {
            "weather": mapped_weather,
            "temperature": round(data["main"]["temp"], 1),
            "description": data["weather"][0]["description"],
            "humidity": data["main"]["humidity"],
            "wind_speed": data["wind"]["speed"],
            "source": "OpenWeatherMap (Live)",
        }
    except Exception as e:
        print(f"[WARN] Weather API error: {e}")
        return None


def get_weather_for_location(location_name, locations_dict=None):
    """
    Try to get live weather for a location; fall back to defaults.

    Parameters
    ----------
    location_name : str
    locations_dict : dict — location → {lat, lng, ...}

    Returns
    -------
    dict with weather info
    """
    if locations_dict and location_name in locations_dict:
        loc = locations_dict[location_name]
        live = fetch_live_weather(loc.get("lat", 40.7128), loc.get("lng", -74.0060))
        if live:
            return live

    # Fallback
    return {
        "weather": "Clear",
        "temperature": 65.0,
        "description": "default (no API key)",
        "humidity": 50,
        "wind_speed": 5.0,
        "source": "Fallback (configure API key for live data)",
    }


# ── Traffic API Stub ───────────────────────────────────────────────────

def fetch_live_traffic(origin_lat, origin_lng, dest_lat, dest_lng):
    """
    STUB: Fetch live traffic data.

    To integrate with Google Maps Directions API:
    1. Get an API key from https://console.cloud.google.com/
    2. Enable the Directions API
    3. Replace this stub with:

        import googlemaps
        gmaps = googlemaps.Client(key=API_KEY)
        result = gmaps.directions(
            origin=(origin_lat, origin_lng),
            destination=(dest_lat, dest_lng),
            departure_time=datetime.now(),
        )
        # Parse result for duration_in_traffic, distance, etc.

    For now, returns None to signal that predictions should use ML models.
    """
    # Check if user has configured a Google Maps API key
    google_key = os.environ.get("GOOGLE_MAPS_API_KEY", "")
    if not google_key:
        return None

    # Placeholder for actual integration
    return None


def check_api_status():
    """Check which APIs are configured and available."""
    status = {
        "openweather": {
            "configured": bool(get_api_key()),
            "key_hint": get_api_key()[:8] + "..." if get_api_key() else "Not set",
        },
        "google_maps": {
            "configured": bool(os.environ.get("GOOGLE_MAPS_API_KEY", "")),
            "key_hint": "Not set (optional)",
        },
    }
    return status
