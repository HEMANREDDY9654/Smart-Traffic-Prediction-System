"""
Smart Recommendation module for the Smart Traffic Prediction System.
Suggests the best travel times and generates contextual traffic tips.
"""

import numpy as np


def find_best_travel_time(predict_func, location, day_of_week, weather,
                          temperature, holiday, artifacts, top_n=3):
    """
    Scan all 24 hours and find the best (lowest-traffic) travel windows.

    Parameters
    ----------
    predict_func : callable — predict_traffic function
    location : str — target location
    day_of_week : int — 0=Monday .. 6=Sunday
    weather : str — weather condition
    temperature : float — temperature in °F
    holiday : int — 0 or 1
    artifacts : dict — model artifacts
    top_n : int — number of best slots to return

    Returns
    -------
    list of dicts: [{hour, volume, congestion, traffic_score}, ...]
    """
    hourly = []
    for h in range(24):
        try:
            pred = predict_func(
                hour=h, day_of_week=day_of_week, weather=weather,
                location=location, temperature=temperature,
                holiday=holiday, artifacts=artifacts,
            )
            hourly.append({
                "hour": h,
                "hour_label": f"{h:02d}:00",
                "volume": pred["predicted_volume"],
                "congestion": pred["congestion_level"],
                "traffic_score": pred.get("traffic_score", 50),
                "confidence": pred.get("confidence", 0),
            })
        except Exception:
            pass

    # Sort by volume (ascending = best first)
    hourly.sort(key=lambda x: x["volume"])

    return hourly[:top_n], hourly


def generate_smart_tips(prediction_result, best_times=None):
    """
    Generate contextual travel tips based on the current prediction.

    Parameters
    ----------
    prediction_result : dict — output from predict_traffic()
    best_times : list — output from find_best_travel_time() (optional)

    Returns
    -------
    list of str — actionable tips
    """
    tips = []
    congestion = prediction_result.get("congestion_level", "Medium")
    volume = prediction_result.get("predicted_volume", 0)
    hour = prediction_result.get("inputs", {}).get("hour", 12)
    weather = prediction_result.get("inputs", {}).get("weather", "Clear")
    traffic_score = prediction_result.get("traffic_score", 50)

    # Congestion-based tips
    if congestion == "High":
        tips.append("🚨 **Avoid this time slot** — traffic is at its heaviest.")
        tips.append("⏰ Consider traveling 2–3 hours earlier or later.")
        if weather in ("Rain", "Snow", "Fog"):
            tips.append(f"🌧️ **{weather}** makes conditions worse — allow extra travel time.")
    elif congestion == "Medium":
        tips.append("⚠️ **Moderate traffic expected** — plan for slight delays.")
        if 7 <= hour <= 9 or 17 <= hour <= 19:
            tips.append("🕐 You're in a peak commute window — shifting by 30 min may help.")
    else:
        tips.append("✅ **Great time to travel!** Traffic is light.")

    # Time-based tips
    if hour >= 22 or hour <= 5:
        tips.append("🌙 Late night / early morning — roads are usually clear.")
    elif 11 <= hour <= 14:
        tips.append("☀️ Midday travel is generally smoother than morning/evening rush.")

    # Best-time suggestions
    if best_times and congestion != "Low":
        best = best_times[0]
        tips.append(
            f"💡 **Best time today**: **{best['hour_label']}** — "
            f"only {best['volume']:,} vehicles/hr ({best['congestion']} congestion)."
        )

    # Traffic score tips
    if traffic_score >= 80:
        tips.append("📊 Traffic score is very high — consider public transit or remote work.")
    elif traffic_score <= 20:
        tips.append("📊 Traffic score is very low — ideal driving conditions!")

    return tips


def get_time_category(hour):
    """Categorize hour into a human-readable time period."""
    if 5 <= hour < 9:
        return "🌅 Early Morning Rush"
    elif 9 <= hour < 12:
        return "☀️ Late Morning"
    elif 12 <= hour < 14:
        return "🍽️ Lunch Hour"
    elif 14 <= hour < 17:
        return "🏢 Afternoon"
    elif 17 <= hour < 20:
        return "🌆 Evening Rush"
    elif 20 <= hour < 23:
        return "🌙 Evening"
    else:
        return "🌃 Night"
