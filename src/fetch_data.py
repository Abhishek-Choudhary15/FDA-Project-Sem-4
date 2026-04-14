import os
import requests

API_KEY = os.getenv("OPENWEATHER_API_KEY")

if not API_KEY:
    raise RuntimeError("OPENWEATHER_API_KEY not set in environment variables.")


def get_coordinates(city: str):
    """Get lat/lon for a city using OpenWeather Geocoding API."""
    url = "http://api.openweathermap.org/geo/1.0/direct"
    params = {
        "q": city,
        "limit": 1,
        "appid": API_KEY
    }
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    data = r.json()

    if not data:
        raise ValueError(f"City not found: {city}")

    return data[0]["lat"], data[0]["lon"]


def get_air_quality(lat: float, lon: float):
    """Fetch pollutant components for given coordinates."""
    url = "http://api.openweathermap.org/data/2.5/air_pollution"
    params = {
        "lat": lat,
        "lon": lon,
        "appid": API_KEY
    }
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    data = r.json()

    comp = data["list"][0]["components"]

    # Map to your model's feature names
    return {
        "co": comp["co"],
        "no2": comp["no2"],
        "o3": comp["o3"],
        "pm10": comp["pm10"],
        "pm25": comp["pm2_5"],
        "so2": comp["so2"]
    }