"""
Generate synthetic traffic dataset for the Smart Traffic Prediction System — Ultimate Version.
Creates ~52,560 rows of hourly traffic data spanning 3 years across 10 city locations.
Each location has real-world-style lat/lng coordinates for map visualization.
"""

import pandas as pd
import numpy as np
import os


# ── City Locations with coordinates (simulated US metro area) ──────────
LOCATIONS = {
    "Downtown":        {"lat": 40.7128, "lng": -74.0060, "base_volume": 5500},
    "Highway_101":     {"lat": 40.7300, "lng": -73.9350, "base_volume": 7000},
    "Suburb_East":     {"lat": 40.6892, "lng": -73.9200, "base_volume": 3500},
    "Industrial_Zone": {"lat": 40.7400, "lng": -74.0300, "base_volume": 4000},
    "Airport_Road":    {"lat": 40.6413, "lng": -73.7781, "base_volume": 4500},
    "University_Ave":  {"lat": 40.7295, "lng": -73.9965, "base_volume": 3800},
    "Mall_District":   {"lat": 40.7580, "lng": -73.9855, "base_volume": 4200},
    "Hospital_Blvd":   {"lat": 40.7644, "lng": -73.9535, "base_volume": 3200},
    "Tech_Park":       {"lat": 40.7410, "lng": -74.0018, "base_volume": 4800},
    "Waterfront_Dr":   {"lat": 40.6997, "lng": -74.0400, "base_volume": 3000},
}

# ── Route Network (for alternate route suggestions) ────────────────────
ROUTE_NETWORK = {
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


def generate_traffic_data():
    """Generate a realistic synthetic traffic dataset."""
    np.random.seed(42)

    start_date = "2021-01-01"
    end_date = "2023-12-31"
    weather_conditions = ["Clear", "Cloudy", "Rain", "Snow", "Fog"]

    # US public holidays (month, day)
    holidays = [
        (1, 1), (1, 15), (2, 19), (5, 28), (7, 4),
        (9, 3), (10, 8), (11, 22), (12, 25),
    ]

    # Hourly traffic volume profiles
    hourly_profile = {
        0: 0.15, 1: 0.10, 2: 0.08, 3: 0.07, 4: 0.10, 5: 0.20,
        6: 0.45, 7: 0.75, 8: 0.95, 9: 0.80, 10: 0.65, 11: 0.60,
        12: 0.70, 13: 0.65, 14: 0.60, 15: 0.70, 16: 0.85, 17: 1.00,
        18: 0.90, 19: 0.70, 20: 0.50, 21: 0.40, 22: 0.30, 23: 0.20,
    }

    day_profile = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.05, 4: 1.10, 5: 0.75, 6: 0.60}
    weather_impact = {"Clear": 1.0, "Cloudy": 0.95, "Rain": 0.80, "Snow": 0.60, "Fog": 0.75}

    month_temps = {
        1: 30, 2: 33, 3: 45, 4: 55, 5: 65, 6: 78,
        7: 85, 8: 83, 9: 72, 10: 58, 11: 42, 12: 32,
    }

    date_range = pd.date_range(start=start_date, end=end_date, freq="h")
    location_names = list(LOCATIONS.keys())

    records = []
    for dt in date_range:
        location = np.random.choice(location_names)
        loc_info = LOCATIONS[location]
        weather = np.random.choice(weather_conditions, p=[0.40, 0.25, 0.20, 0.08, 0.07])

        base_temp = month_temps[dt.month]
        temperature = base_temp + np.random.normal(0, 5)
        is_holiday = 1 if (dt.month, dt.day) in holidays else 0

        base = loc_info["base_volume"]
        hour_mult = hourly_profile[dt.hour]
        day_mult = day_profile[dt.dayofweek]
        weather_mult = weather_impact[weather]
        holiday_mult = 0.65 if is_holiday else 1.0

        volume = base * hour_mult * day_mult * weather_mult * holiday_mult
        volume += np.random.normal(0, volume * 0.10)
        volume = max(int(volume), 50)

        records.append({
            "date_time": dt,
            "traffic_volume": volume,
            "temperature": round(temperature, 1),
            "weather": weather,
            "holiday": is_holiday,
            "location": location,
            "latitude": loc_info["lat"],
            "longitude": loc_info["lng"],
        })

    df = pd.DataFrame(records)

    # Inject ~2% missing values
    n_missing = int(len(df) * 0.02)
    for col in ["traffic_volume", "temperature"]:
        idx = np.random.choice(df.index, size=n_missing // 2, replace=False)
        df.loc[idx, col] = np.nan

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/traffic_data.csv", index=False)

    # Save location metadata
    loc_df = pd.DataFrame([
        {"location": k, "latitude": v["lat"], "longitude": v["lng"], "base_volume": v["base_volume"]}
        for k, v in LOCATIONS.items()
    ])
    loc_df.to_csv("data/locations.csv", index=False)

    # Save route network
    import json
    with open("data/route_network.json", "w") as f:
        json.dump(ROUTE_NETWORK, f, indent=2)

    print(f"[OK] Dataset generated: {len(df)} rows -> data/traffic_data.csv")
    print(f"   Locations: {len(LOCATIONS)} -> data/locations.csv")
    print(f"   Routes: {sum(len(v) for v in ROUTE_NETWORK.values())} connections -> data/route_network.json")
    print(f"   Date range: {df['date_time'].min()} -> {df['date_time'].max()}")
    return df


if __name__ == "__main__":
    generate_traffic_data()
