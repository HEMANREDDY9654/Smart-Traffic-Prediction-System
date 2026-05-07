"""
🚦 Smart Traffic Prediction System — Ultimate Version
Top-level convenience script for training all ML models.

Usage:
    python train_model.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.train_models import train_all_models


if __name__ == "__main__":
    print("=" * 60)
    print("  SMART TRAFFIC PREDICTION SYSTEM - MODEL TRAINER")
    print("=" * 60)

    # Check dataset exists
    if not os.path.exists("data/traffic_data.csv"):
        print("\n[WARN] Dataset not found! Generating synthetic data first...")
        from generate_data import generate_traffic_data
        generate_traffic_data()
        print()

    results = train_all_models()
    print("\n[OK] Training complete! Run 'streamlit run app.py' to launch the dashboard.")
