"""
Data processing module for the Smart Traffic Prediction System.
Handles loading, cleaning, feature engineering, and encoding.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os
import joblib


def load_data(filepath="data/traffic_data.csv"):
    """Load the traffic dataset from CSV."""
    df = pd.read_csv(filepath, parse_dates=["date_time"])
    print(f"[DATA] Loaded {len(df)} rows from {filepath}")
    return df


def clean_data(df):
    """Handle missing values and outliers."""
    df = df.copy()

    # Forward-fill then backward-fill for time-series continuity
    df["traffic_volume"] = df["traffic_volume"].ffill().bfill()

    # Fill missing temperature with monthly median
    if df["temperature"].isnull().any():
        df["date_time"] = pd.to_datetime(df["date_time"])
        monthly_median = df.groupby(df["date_time"].dt.month)["temperature"].transform("median")
        df["temperature"] = df["temperature"].fillna(monthly_median)

    # Fill any remaining missing categorical values
    df["weather"] = df["weather"].fillna("Clear")
    df["location"] = df["location"].fillna("Downtown")
    df["holiday"] = df["holiday"].fillna(0).astype(int)

    print(f"[CLEAN] Cleaned data - remaining nulls: {df.isnull().sum().sum()}")
    return df


def engineer_features(df):
    """Create derived features from date_time."""
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"])

    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek
    df["month"] = df["date_time"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["day_name"] = df["date_time"].dt.day_name()

    print(f"[FEATURES] Engineered features: hour, day_of_week, month, is_weekend")
    return df


def encode_categoricals(df, fit=True, encoders=None):
    """Label-encode categorical columns (weather, location)."""
    df = df.copy()
    cat_cols = ["weather", "location"]

    if fit:
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[f"{col}_encoded"] = le.fit_transform(df[col])
            encoders[col] = le
        # Save encoders
        os.makedirs("models", exist_ok=True)
        joblib.dump(encoders, "models/label_encoders.pkl")
        print(f"[ENCODE] Encoded categoricals and saved encoders to models/label_encoders.pkl")
    else:
        if encoders is None:
            encoders = joblib.load("models/label_encoders.pkl")
        for col in cat_cols:
            le = encoders[col]
            df[f"{col}_encoded"] = le.transform(df[col])

    return df, encoders


def classify_congestion(df):
    """Classify traffic volume into congestion levels using percentiles."""
    df = df.copy()
    q33 = df["traffic_volume"].quantile(0.33)
    q66 = df["traffic_volume"].quantile(0.66)

    conditions = [
        df["traffic_volume"] <= q33,
        (df["traffic_volume"] > q33) & (df["traffic_volume"] <= q66),
        df["traffic_volume"] > q66,
    ]
    labels = ["Low", "Medium", "High"]
    df["congestion_level"] = np.select(conditions, labels, default="Medium")

    print(f"[THRESHOLD] Congestion thresholds - Low: <={q33:.0f}, Medium: <={q66:.0f}, High: >{q66:.0f}")
    return df, {"low": q33, "high": q66}


def prepare_features(df):
    """Return feature matrix X and target y for ML training."""
    feature_cols = ["hour", "day_of_week", "month", "is_weekend",
                    "temperature", "holiday", "weather_encoded", "location_encoded"]
    X = df[feature_cols].values
    y = df["traffic_volume"].values
    return X, y, feature_cols


def full_pipeline(filepath="data/traffic_data.csv"):
    """Run the complete data processing pipeline."""
    df = load_data(filepath)
    df = clean_data(df)
    df = engineer_features(df)
    df, encoders = encode_categoricals(df)
    df, thresholds = classify_congestion(df)
    print(f"\n[OK] Pipeline complete - {len(df)} rows, {len(df.columns)} columns")
    return df, encoders, thresholds


if __name__ == "__main__":
    df, encoders, thresholds = full_pipeline()
    print("\nSample data:")
    print(df.head())
    print("\nColumn dtypes:")
    print(df.dtypes)
