"""
Map utilities for the Smart Traffic Prediction System — Ultimate Version.
Creates Folium maps with color-coded congestion markers.
"""

import folium
import json
import os
import pandas as pd


# Location coordinates
LOCATIONS = {
    "Downtown":        {"lat": 40.7128, "lng": -74.0060},
    "Highway_101":     {"lat": 40.7300, "lng": -73.9350},
    "Suburb_East":     {"lat": 40.6892, "lng": -73.9200},
    "Industrial_Zone": {"lat": 40.7400, "lng": -74.0300},
    "Airport_Road":    {"lat": 40.6413, "lng": -73.7781},
    "University_Ave":  {"lat": 40.7295, "lng": -73.9965},
    "Mall_District":   {"lat": 40.7580, "lng": -73.9855},
    "Hospital_Blvd":   {"lat": 40.7644, "lng": -73.9535},
    "Tech_Park":       {"lat": 40.7410, "lng": -74.0018},
    "Waterfront_Dr":   {"lat": 40.6997, "lng": -74.0400},
}

CONGESTION_COLORS = {
    "Low": "#00b894",
    "Medium": "#fdcb6e",
    "High": "#e74c3c",
}

CONGESTION_ICONS = {
    "Low": "ok-sign",
    "Medium": "warning-sign",
    "High": "remove-sign",
}


def create_congestion_map(selected_location=None, congestion_level="Medium",
                          predicted_volume=0, all_predictions=None):
    """
    Create a Folium map showing congestion at city locations.

    Parameters
    ----------
    selected_location : str — the user-selected location to highlight
    congestion_level : str — congestion level for the selected location
    predicted_volume : int — predicted volume for the selected location
    all_predictions : dict — {location: {volume, congestion}} for all locations (optional)

    Returns
    -------
    folium.Map
    """
    # Center the map on the city
    m = folium.Map(
        location=[40.7128, -73.9800],
        zoom_start=12,
        tiles="CartoDB dark_matter",
    )

    for loc_name, coords in LOCATIONS.items():
        if loc_name == selected_location:
            color = CONGESTION_COLORS.get(congestion_level, "#fdcb6e")
            icon_name = CONGESTION_ICONS.get(congestion_level, "info-sign")
            volume = predicted_volume
            level = congestion_level
            radius = 18
            opacity = 1.0
        elif all_predictions and loc_name in all_predictions:
            pred = all_predictions[loc_name]
            color = CONGESTION_COLORS.get(pred["congestion"], "#fdcb6e")
            icon_name = CONGESTION_ICONS.get(pred["congestion"], "info-sign")
            volume = pred["volume"]
            level = pred["congestion"]
            radius = 12
            opacity = 0.75
        else:
            color = "#95a5a6"
            icon_name = "info-sign"
            volume = "—"
            level = "No data"
            radius = 8
            opacity = 0.5

        popup_html = f"""
        <div style="font-family:Inter,sans-serif; min-width:180px;">
            <h4 style="margin:0 0 8px 0; color:{color};">
                📍 {loc_name.replace('_', ' ')}
            </h4>
            <table style="width:100%; font-size:13px;">
                <tr><td>🚗 Volume:</td><td><b>{volume:,}</b>/hr</td></tr>
                <tr><td>🚦 Level:</td>
                    <td><span style="background:{color}; color:#fff; padding:2px 8px;
                         border-radius:10px; font-size:11px;">{level}</span></td></tr>
            </table>
        </div>
        """ if volume != "—" else f"""
        <div style="font-family:Inter,sans-serif;">
            <h4 style="margin:0;">📍 {loc_name.replace('_', ' ')}</h4>
            <p style="color:#888;">No prediction data</p>
        </div>
        """

        # Use CircleMarker for the selected location, regular markers for others
        if loc_name == selected_location:
            # Pulsing circle for selected location
            folium.CircleMarker(
                location=[coords["lat"], coords["lng"]],
                radius=radius,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.6,
                weight=3,
                popup=folium.Popup(popup_html, max_width=250),
                tooltip=f"{loc_name.replace('_', ' ')} — {level}",
            ).add_to(m)

            # Add a larger translucent circle for emphasis
            folium.CircleMarker(
                location=[coords["lat"], coords["lng"]],
                radius=30,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.15,
                weight=1,
            ).add_to(m)
        else:
            folium.CircleMarker(
                location=[coords["lat"], coords["lng"]],
                radius=radius,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.4 * opacity,
                weight=2,
                popup=folium.Popup(popup_html, max_width=250),
                tooltip=f"{loc_name.replace('_', ' ')} — {level}",
            ).add_to(m)

    # Add a legend
    legend_html = """
    <div style="position:fixed; bottom:30px; left:30px; z-index:1000;
         background:rgba(0,0,0,0.8); padding:12px 16px; border-radius:10px;
         font-family:Inter,sans-serif; font-size:12px; color:#fff;">
        <b>🚦 Congestion Levels</b><br>
        <span style="color:#00b894;">●</span> Low &nbsp;
        <span style="color:#fdcb6e;">●</span> Medium &nbsp;
        <span style="color:#e74c3c;">●</span> High
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    return m


def get_all_location_predictions(predict_func, hour, day_of_week, weather,
                                  temperature, holiday, artifacts):
    """
    Get predictions for all locations at the same time/weather conditions.

    Returns dict: {location: {volume, congestion}}
    """
    results = {}
    for loc_name in LOCATIONS:
        try:
            pred = predict_func(
                hour=hour, day_of_week=day_of_week, weather=weather,
                location=loc_name, temperature=temperature,
                holiday=holiday, artifacts=artifacts,
            )
            results[loc_name] = {
                "volume": pred["predicted_volume"],
                "congestion": pred["congestion_level"],
            }
        except Exception:
            pass
    return results
