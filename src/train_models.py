"""
Model training module for the Smart Traffic Prediction System.
Trains Linear Regression, Random Forest, and LSTM models.
"""

import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Import data processing
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_processing import full_pipeline, prepare_features


def train_linear_regression(X_train, y_train, X_test, y_test):
    """Train a Linear Regression model."""
    print("\n[LR] Training Linear Regression...")
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    print(f"   RMSE: {metrics['rmse']:.2f} | MAE: {metrics['mae']:.2f} | R²: {metrics['r2']:.4f}")

    return model, metrics, y_pred


def train_random_forest(X_train, y_train, X_test, y_test):
    """Train a Random Forest Regressor."""
    print("\n[RF] Training Random Forest Regressor...")
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    print(f"   RMSE: {metrics['rmse']:.2f} | MAE: {metrics['mae']:.2f} | R²: {metrics['r2']:.4f}")

    return model, metrics, y_pred


def train_gradient_boosting(X_train, y_train, X_test, y_test):
    """Train a Gradient Boosting Regressor."""
    print("\n[GB] Training Gradient Boosting Regressor...")
    model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    print(f"   RMSE: {metrics['rmse']:.2f} | MAE: {metrics['mae']:.2f} | R²: {metrics['r2']:.4f}")

    return model, metrics, y_pred


def train_lstm(X_train, y_train, X_test, y_test):
    """Train an LSTM model for time-series prediction."""
    print("\n[LSTM] Training LSTM Model...")

    # Suppress TF warnings
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping

    # Scale features
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1))

    # Reshape for LSTM: (samples, timesteps, features)
    X_train_lstm = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
    X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

    # Build model
    model = Sequential([
        LSTM(64, activation="relu", input_shape=(1, X_train_scaled.shape[1]),
             return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation="relu"),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1),
    ])

    model.compile(optimizer="adam", loss="mse", metrics=["mae"])

    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

    model.fit(
        X_train_lstm, y_train_scaled,
        epochs=50,
        batch_size=64,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=0,
    )

    # Predict
    y_pred_scaled = model.predict(X_test_lstm, verbose=0)
    y_pred = scaler_y.inverse_transform(y_pred_scaled).flatten()

    metrics = evaluate_model(y_test, y_pred)
    print(f"   RMSE: {metrics['rmse']:.2f} | MAE: {metrics['mae']:.2f} | R²: {metrics['r2']:.4f}")

    # Save scalers
    joblib.dump(scaler_X, "models/lstm_scaler_X.pkl")
    joblib.dump(scaler_y, "models/lstm_scaler_y.pkl")

    return model, metrics, y_pred


def evaluate_model(y_true, y_pred):
    """Calculate RMSE, MAE, and R² score."""
    return {
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def train_all_models():
    """Train all models and save the best one."""
    # Load and process data
    df, encoders, thresholds = full_pipeline()
    X, y, feature_cols = prepare_features(df)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"\n[INFO] Training set: {len(X_train)} samples")
    print(f"[INFO] Test set:     {len(X_test)} samples")

    os.makedirs("models", exist_ok=True)

    # Train models
    lr_model, lr_metrics, lr_pred = train_linear_regression(X_train, y_train, X_test, y_test)
    rf_model, rf_metrics, rf_pred = train_random_forest(X_train, y_train, X_test, y_test)
    gb_model, gb_metrics, gb_pred = train_gradient_boosting(X_train, y_train, X_test, y_test)
    lstm_model, lstm_metrics, lstm_pred = train_lstm(X_train, y_train, X_test, y_test)

    # Save models
    joblib.dump(lr_model, "models/linear_regression.pkl")
    joblib.dump(rf_model, "models/random_forest.pkl")
    joblib.dump(gb_model, "models/gradient_boosting.pkl")
    lstm_model.save("models/lstm_model.h5")

    # Save feature column names
    joblib.dump(feature_cols, "models/feature_columns.pkl")

    # Save thresholds
    joblib.dump(thresholds, "models/congestion_thresholds.pkl")

    # Comparison
    results = {
        "Linear Regression": lr_metrics,
        "Random Forest": rf_metrics,
        "Gradient Boosting": gb_metrics,
        "LSTM": lstm_metrics,
    }

    # Save results
    joblib.dump(results, "models/model_results.pkl")

    print("\n" + "=" * 60)
    print("  📋 MODEL COMPARISON")
    print("=" * 60)
    print(f"{'Model':<22} {'RMSE':>10} {'MAE':>10} {'R²':>10}")
    print("-" * 55)
    for name, m in results.items():
        print(f"{name:<22} {m['rmse']:>10.2f} {m['mae']:>10.2f} {m['r2']:>10.4f}")

    # Best model
    best_name = max(results, key=lambda k: results[k]["r2"])
    print(f"\n[BEST] Best Model: {best_name} (R2 = {results[best_name]['r2']:.4f})")

    joblib.dump(best_name, "models/best_model_name.pkl")
    print("[OK] All models saved to models/")

    return results


if __name__ == "__main__":
    train_all_models()
