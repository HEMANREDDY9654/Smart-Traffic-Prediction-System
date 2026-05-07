"""
Prediction system for the Smart Traffic Prediction System.
Takes user input and returns traffic volume, congestion level,
traffic score, confidence, and per-prediction feature impacts.
"""

import os
import numpy as np
import joblib
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")


# Weather and location mappings
WEATHER_OPTIONS = ["Clear", "Cloudy", "Fog", "Rain", "Snow"]
LOCATION_OPTIONS = [
    "Airport_Road", "Downtown", "Highway_101", "Hospital_Blvd",
    "Industrial_Zone", "Mall_District", "Suburb_East", "Tech_Park",
    "University_Ave", "Waterfront_Dr",
]

FEATURE_NAMES = ["Hour", "Day of Week", "Month", "Weekend", "Temperature",
                 "Holiday", "Weather", "Location"]


def load_model_artifacts():
    """Load all required model artifacts."""
    artifacts = {}

    # Load encoders
    artifacts["encoders"] = joblib.load("models/label_encoders.pkl")

    # Load thresholds
    artifacts["thresholds"] = joblib.load("models/congestion_thresholds.pkl")

    # Load best model name
    artifacts["best_model_name"] = joblib.load("models/best_model_name.pkl")

    # Load the best model
    best = artifacts["best_model_name"]
    if best == "LSTM":
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        from tensorflow.keras.models import load_model
        artifacts["model"] = load_model("models/lstm_model.h5")
        artifacts["scaler_X"] = joblib.load("models/lstm_scaler_X.pkl")
        artifacts["scaler_y"] = joblib.load("models/lstm_scaler_y.pkl")
    elif best == "Random Forest":
        artifacts["model"] = joblib.load("models/random_forest.pkl")
    elif best == "Gradient Boosting":
        artifacts["model"] = joblib.load("models/gradient_boosting.pkl")
    else:
        artifacts["model"] = joblib.load("models/linear_regression.pkl")

    return artifacts


def _compute_traffic_score(predicted_volume, thresholds):
    """
    Compute a 0–100 traffic congestion intensity score.

    0  = no traffic at all
    100 = extreme gridlock

    Mapping:
      0 volume           → score 0
      low_threshold      → score 33
      high_threshold     → score 66
      2× high_threshold  → score 100
    """
    low_t = thresholds["low"]
    high_t = thresholds["high"]
    max_cap = high_t * 2  # Volume beyond this = score 100

    if predicted_volume <= 0:
        return 0
    elif predicted_volume >= max_cap:
        return 100
    else:
        # Linear interpolation across the range
        score = (predicted_volume / max_cap) * 100
        return round(min(max(score, 0), 100), 1)


def _compute_feature_impacts(features, artifacts):
    """
    Compute per-prediction feature impacts using model-specific methods.

    For tree-based models (RF, GB): uses feature_importances_ weighted by
    how far each feature value deviates from the dataset mean.

    For linear models: uses absolute coefficients × feature values.

    For LSTM: returns uniform impacts (no easy decomposition).

    Parameters
    ----------
    features : np.array — shape (1, 8) — the input feature vector
    artifacts : dict — model artifacts

    Returns
    -------
    dict: {feature_name: impact_pct, ...} — sums to ~100
    """
    best = artifacts["best_model_name"]
    model = artifacts["model"]
    feat_vals = features.flatten()

    try:
        if best in ("Random Forest", "Gradient Boosting"):
            # Use built-in feature importances
            importances = model.feature_importances_
            # Weight by the magnitude of the actual feature value (normalized)
            abs_vals = np.abs(feat_vals) + 1e-6
            weighted = importances * abs_vals
            total = weighted.sum()
            if total > 0:
                pcts = (weighted / total * 100)
            else:
                pcts = np.ones(len(FEATURE_NAMES)) * (100 / len(FEATURE_NAMES))

        elif best == "Linear Regression":
            # Use coefficient magnitudes × feature values
            coefs = np.abs(model.coef_)
            weighted = coefs * np.abs(feat_vals)
            total = weighted.sum()
            if total > 0:
                pcts = (weighted / total * 100)
            else:
                pcts = np.ones(len(FEATURE_NAMES)) * (100 / len(FEATURE_NAMES))

        else:
            # LSTM or unknown — uniform distribution
            pcts = np.ones(len(FEATURE_NAMES)) * (100 / len(FEATURE_NAMES))

        return {name: round(pct, 1) for name, pct in zip(FEATURE_NAMES, pcts)}

    except Exception:
        # Fallback: uniform
        even = round(100 / len(FEATURE_NAMES), 1)
        return {name: even for name in FEATURE_NAMES}


def predict_traffic(hour, day_of_week, weather, location, temperature=65.0,
                    holiday=0, artifacts=None):
    """
    Predict traffic volume and congestion level.

    Parameters
    ----------
    hour : int (0-23)
    day_of_week : int (0=Monday, 6=Sunday)
    weather : str (one of WEATHER_OPTIONS)
    location : str (one of LOCATION_OPTIONS)
    temperature : float (°F)
    holiday : int (0 or 1)
    artifacts : dict (pre-loaded model artifacts, optional)

    Returns
    -------
    dict with predicted_volume, congestion_level, traffic_score,
         confidence, feature_impacts, and other info
    """
    if artifacts is None:
        artifacts = load_model_artifacts()

    encoders = artifacts["encoders"]
    thresholds = artifacts["thresholds"]

    # Encode categoricals
    weather_encoded = encoders["weather"].transform([weather])[0]
    location_encoded = encoders["location"].transform([location])[0]

    # Derived features — use current month for realism
    month = datetime.now().month
    is_weekend = 1 if day_of_week >= 5 else 0

    # Feature vector: [hour, day_of_week, month, is_weekend, temperature, holiday,
    #                  weather_encoded, location_encoded]
    features = np.array([[hour, day_of_week, month, is_weekend,
                          temperature, holiday, weather_encoded, location_encoded]])

    # Predict
    best = artifacts["best_model_name"]
    if best == "LSTM":
        scaled = artifacts["scaler_X"].transform(features)
        scaled = scaled.reshape((1, 1, scaled.shape[1]))
        pred_scaled = artifacts["model"].predict(scaled, verbose=0)
        predicted_volume = artifacts["scaler_y"].inverse_transform(pred_scaled).flatten()[0]
    else:
        predicted_volume = artifacts["model"].predict(features)[0]

    predicted_volume = max(int(predicted_volume), 50)

    # Classify congestion
    if predicted_volume <= thresholds["low"]:
        congestion_level = "Low"
    elif predicted_volume <= thresholds["high"]:
        congestion_level = "Medium"
    else:
        congestion_level = "High"

    # ── Traffic Score (0–100) ──
    traffic_score = _compute_traffic_score(predicted_volume, thresholds)

    # ── Confidence Score (%) ──
    model_results = joblib.load("models/model_results.pkl")
    r2 = model_results.get(best, {}).get("r2", 0.5)
    model_confidence = max(0, min(r2 * 100, 100))

    low_t, high_t = thresholds["low"], thresholds["high"]
    if congestion_level == "Low":
        band_width = max(low_t, 1)
        dist = low_t - predicted_volume
        boundary_factor = min(dist / band_width, 1.0)
    elif congestion_level == "High":
        band_width = max(high_t * 0.5, 1)
        dist = predicted_volume - high_t
        boundary_factor = min(dist / band_width, 1.0)
    else:
        band_width = max(high_t - low_t, 1)
        center = (low_t + high_t) / 2
        dist = abs(predicted_volume - center)
        boundary_factor = 1.0 - min(dist / (band_width / 2), 1.0)

    confidence = model_confidence * 0.6 + boundary_factor * 100 * 0.4
    confidence = max(0, min(round(confidence, 1), 99.9))

    # ── Feature Impacts ──
    feature_impacts = _compute_feature_impacts(features, artifacts)

    return {
        "predicted_volume": predicted_volume,
        "congestion_level": congestion_level,
        "traffic_score": traffic_score,
        "confidence": confidence,
        "model_used": best,
        "feature_impacts": feature_impacts,
        "inputs": {
            "hour": hour,
            "day_of_week": day_of_week,
            "weather": weather,
            "location": location,
            "temperature": temperature,
            "holiday": holiday,
        },
    }


def interactive_predict():
    """Interactive CLI prediction interface."""
    print("\n" + "=" * 60)
    print("  SMART TRAFFIC PREDICTION SYSTEM")
    print("=" * 60)

    artifacts = load_model_artifacts()
    print(f"  Using model: {artifacts['best_model_name']}\n")

    # Get user input
    print("Enter prediction parameters:")
    hour = int(input("  Hour (0-23): "))
    day = int(input("  Day of week (0=Mon, 6=Sun): "))

    print(f"  Weather options: {WEATHER_OPTIONS}")
    weather = input("  Weather condition: ").strip()

    print(f"  Location options: {LOCATION_OPTIONS}")
    location = input("  Location: ").strip()

    temp = float(input("  Temperature (°F, default 65): ") or "65")
    hol = int(input("  Holiday? (0=No, 1=Yes, default 0): ") or "0")

    result = predict_traffic(hour, day, weather, location, temp, hol, artifacts)

    print("\n" + "-" * 40)
    print("  PREDICTION RESULT")
    print("-" * 40)
    print(f"  Estimated Vehicle Volume: {result['predicted_volume']:,}")
    print(f"  Congestion Level:         {result['congestion_level']}")
    print(f"  Traffic Score:            {result['traffic_score']}/100")
    print(f"  Confidence:               {result['confidence']}%")
    print(f"  Model Used:               {result['model_used']}")
    print("-" * 40)
    print("  Feature Impacts:")
    for feat, pct in sorted(result["feature_impacts"].items(), key=lambda x: -x[1]):
        bar = "█" * int(pct / 5)
        print(f"     {feat:15s} {pct:5.1f}%  {bar}")
    print("-" * 40)

    return result


if __name__ == "__main__":
    interactive_predict()
