"""
SQLite Database module for the Smart Traffic Prediction System — Ultimate Version.
Stores prediction logs and provides analytics queries.
"""

import sqlite3
import os
from datetime import datetime
import pandas as pd


DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "predictions.db")


def get_connection():
    """Get a SQLite connection, creating the DB if needed."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize the database with required tables."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            hour INTEGER NOT NULL,
            day_of_week INTEGER NOT NULL,
            day_name TEXT NOT NULL,
            weather TEXT NOT NULL,
            location TEXT NOT NULL,
            temperature REAL,
            holiday INTEGER DEFAULT 0,
            predicted_volume INTEGER NOT NULL,
            congestion_level TEXT NOT NULL,
            traffic_score REAL DEFAULT 0,
            confidence REAL DEFAULT 0,
            model_used TEXT NOT NULL,
            weather_source TEXT DEFAULT 'Manual'
        )
    """)

    # Migrate: add traffic_score column if missing (for existing DBs)
    try:
        cursor.execute("ALTER TABLE predictions ADD COLUMN traffic_score REAL DEFAULT 0")
    except Exception:
        pass  # Column already exists

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analytics_cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            metric_name TEXT NOT NULL,
            metric_value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def log_prediction(prediction_result):
    """
    Log a prediction to the database.

    Parameters
    ----------
    prediction_result : dict — output from predict.predict_traffic()
    """
    conn = get_connection()
    cursor = conn.cursor()

    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    inputs = prediction_result.get("inputs", {})
    dow = inputs.get("day_of_week", 0)

    cursor.execute("""
        INSERT INTO predictions 
        (timestamp, hour, day_of_week, day_name, weather, location,
         temperature, holiday, predicted_volume, congestion_level, traffic_score,
         confidence, model_used, weather_source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        inputs.get("hour", 0),
        dow,
        day_names[dow] if 0 <= dow <= 6 else "Unknown",
        inputs.get("weather", "Clear"),
        inputs.get("location", "Downtown"),
        inputs.get("temperature", 65.0),
        inputs.get("holiday", 0),
        prediction_result.get("predicted_volume", 0),
        prediction_result.get("congestion_level", "Medium"),
        prediction_result.get("traffic_score", 0),
        prediction_result.get("confidence", 0),
        prediction_result.get("model_used", "Unknown"),
        prediction_result.get("weather_source", "Manual"),
    ))

    conn.commit()
    conn.close()


def get_prediction_history(limit=100):
    """Get recent prediction history as a DataFrame."""
    conn = get_connection()
    query = f"SELECT * FROM predictions ORDER BY id DESC LIMIT {limit}"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def get_total_predictions():
    """Get total number of predictions made."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM predictions")
    count = cursor.fetchone()[0]
    conn.close()
    return count


def get_busiest_hours():
    """Get the most predicted hours (proxy for busiest hours)."""
    conn = get_connection()
    query = """
        SELECT hour, 
               COUNT(*) as query_count,
               ROUND(AVG(predicted_volume), 0) as avg_volume,
               MAX(congestion_level) as max_congestion
        FROM predictions 
        GROUP BY hour 
        ORDER BY avg_volume DESC
        LIMIT 10
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def get_congested_locations():
    """Get the most congested locations from prediction logs."""
    conn = get_connection()
    query = """
        SELECT location,
               COUNT(*) as total_queries,
               ROUND(AVG(predicted_volume), 0) as avg_volume,
               SUM(CASE WHEN congestion_level = 'High' THEN 1 ELSE 0 END) as high_count,
               ROUND(100.0 * SUM(CASE WHEN congestion_level = 'High' THEN 1 ELSE 0 END) / COUNT(*), 1) as high_pct
        FROM predictions
        GROUP BY location
        ORDER BY avg_volume DESC
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def get_weather_impact_stats():
    """Get average traffic volume by weather condition from prediction logs."""
    conn = get_connection()
    query = """
        SELECT weather,
               COUNT(*) as count,
               ROUND(AVG(predicted_volume), 0) as avg_volume,
               ROUND(AVG(temperature), 1) as avg_temp
        FROM predictions
        GROUP BY weather
        ORDER BY avg_volume DESC
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def clear_history():
    """Clear all prediction history."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM predictions")
    conn.commit()
    conn.close()


# Initialize DB on import
init_db()
