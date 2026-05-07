"""
Route suggestion module for the Smart Traffic Prediction System — Ultimate Version.
Suggests alternate routes when congestion is high.
"""

import json
import os


# Route network loaded from data
def load_route_network():
    """Load the route network from JSON."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "route_network.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    # Fallback hardcoded network
    return {
        "Downtown":        ["Highway_101", "University_Ave", "Tech_Park", "Waterfront_Dr"],
        "Highway_101":     ["Downtown", "Suburb_East", "Airport_Road", "Industrial_Zone"],
        "Suburb_East":     ["Highway_101", "Mall_District", "Airport_Road"],
        "Industrial_Zone": ["Highway_101", "Waterfront_Dr", "Tech_Park"],
        "Airport_Road":    ["Highway_101", "Suburb_East", "Mall_District"],
        "University_Ave":  ["Downtown", "Hospital_Blvd", "Tech_Park"],
        "Mall_District":   ["Suburb_East", "Hospital_Blvd", "Airport_Road"],
        "Hospital_Blvd":   ["University_Ave", "Mall_District", "Tech_Park"],
        "Tech_Park":       ["Downtown", "University_Ave", "Industrial_Zone", "Hospital_Blvd"],
        "Waterfront_Dr":   ["Downtown", "Industrial_Zone"],
    }


def get_alternate_routes(current_location, all_predictions, route_network=None):
    """
    Suggest alternate routes when the current location has high congestion.

    Parameters
    ----------
    current_location : str — the user's selected location
    all_predictions : dict — {location: {volume, congestion}} from map_utils
    route_network : dict — adjacency list of routes (optional)

    Returns
    -------
    list of dicts with alternate route suggestions, sorted by volume (ascending)
    """
    if route_network is None:
        route_network = load_route_network()

    connected = route_network.get(current_location, [])
    if not connected:
        return []

    current_pred = all_predictions.get(current_location, {})
    current_volume = current_pred.get("volume", 0)
    current_congestion = current_pred.get("congestion", "Medium")

    suggestions = []
    for alt_loc in connected:
        if alt_loc in all_predictions:
            alt_pred = all_predictions[alt_loc]
            alt_volume = alt_pred["volume"]
            alt_congestion = alt_pred["congestion"]

            # Calculate savings
            volume_diff = current_volume - alt_volume
            pct_reduction = (volume_diff / current_volume * 100) if current_volume > 0 else 0

            suggestions.append({
                "location": alt_loc,
                "display_name": alt_loc.replace("_", " "),
                "volume": alt_volume,
                "congestion": alt_congestion,
                "volume_saved": max(0, volume_diff),
                "pct_reduction": round(max(0, pct_reduction), 1),
                "is_better": alt_congestion != "High" and volume_diff > 0,
            })

    # Sort: better routes first (lower volume)
    suggestions.sort(key=lambda x: x["volume"])

    return suggestions


def format_route_recommendation(current_location, current_congestion, suggestions):
    """
    Generate a human-readable recommendation message.

    Returns
    -------
    str — recommendation text
    """
    if current_congestion != "High":
        return f"✅ Traffic at **{current_location.replace('_', ' ')}** is manageable. No alternate route needed."

    better = [s for s in suggestions if s["is_better"]]
    if not better:
        return f"⚠️ All nearby routes also have high traffic. Consider delaying your trip."

    best = better[0]
    return (
        f"🔀 **Route Suggestion**: Avoid **{current_location.replace('_', ' ')}** "
        f"(High congestion). Take **{best['display_name']}** instead — "
        f"**{best['pct_reduction']}%** less traffic "
        f"({best['volume']:,} vehicles/hr, {best['congestion']} congestion)."
    )
