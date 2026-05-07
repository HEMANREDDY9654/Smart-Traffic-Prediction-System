"""
Trend Forecasting module for the Smart Traffic Prediction System — Ultimate Version.
Generates time-series forecasts using moving averages and exponential smoothing.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def compute_moving_average(series, window=7):
    """Compute simple moving average."""
    return series.rolling(window=window, min_periods=1).mean()


def compute_exponential_smoothing(series, alpha=0.3):
    """Compute exponential smoothing forecast."""
    result = [series.iloc[0]]
    for i in range(1, len(series)):
        result.append(alpha * series.iloc[i] + (1 - alpha) * result[-1])
    return pd.Series(result, index=series.index)


def forecast_traffic_trend(df, location=None, hours_ahead=24):
    """
    Forecast traffic trend from historical data.

    Parameters
    ----------
    df : pd.DataFrame — processed traffic data with 'date_time', 'traffic_volume', 'location'
    location : str — location to forecast (None = all locations)
    hours_ahead : int — number of hours to forecast ahead

    Returns
    -------
    dict with keys: historical, sma_7, sma_30, ema, forecast_hours, forecast_values
    """
    data = df.copy()
    if location and "location" in data.columns:
        data = data[data["location"] == location]

    if len(data) == 0:
        return None

    # Aggregate by date (daily average)
    if "date_time" in data.columns:
        data["date_time"] = pd.to_datetime(data["date_time"])
        daily = data.set_index("date_time").resample("D")["traffic_volume"].mean().dropna()
    else:
        daily = data.groupby("hour")["traffic_volume"].mean()

    # Moving averages
    sma_7 = compute_moving_average(daily, window=7)
    sma_30 = compute_moving_average(daily, window=30)
    ema = compute_exponential_smoothing(daily, alpha=0.3)

    # Simple forecast: extend exponential smoothing trend
    last_ema = ema.iloc[-1]
    trend = (ema.iloc[-1] - ema.iloc[-min(30, len(ema))]) / min(30, len(ema))

    forecast_values = []
    for i in range(1, hours_ahead + 1):
        # Hourly forecast based on daily trend / 24
        val = last_ema + (trend * i / 24)
        val = max(val, 50)
        forecast_values.append(round(val))

    return {
        "daily_index": daily.index,
        "daily_values": daily.values,
        "sma_7": sma_7.values,
        "sma_30": sma_30.values,
        "ema": ema.values,
        "forecast_hours": list(range(1, hours_ahead + 1)),
        "forecast_values": forecast_values,
        "trend_direction": "📈 Increasing" if trend > 0 else "📉 Decreasing" if trend < 0 else "➡️ Stable",
        "trend_value": round(trend, 2),
    }


def forecast_hourly_pattern(df, location=None):
    """
    Get the average hourly traffic pattern for forecasting.

    Parameters
    ----------
    df : pd.DataFrame — processed traffic data
    location : str — optional location filter

    Returns
    -------
    dict with hourly averages and peak info
    """
    data = df.copy()
    if location and "location" in data.columns:
        data = data[data["location"] == location]

    hourly = data.groupby("hour")["traffic_volume"].agg(["mean", "std", "min", "max"]).reset_index()
    hourly.columns = ["hour", "avg_volume", "std_volume", "min_volume", "max_volume"]

    peak_hour = hourly.loc[hourly["avg_volume"].idxmax()]
    quiet_hour = hourly.loc[hourly["avg_volume"].idxmin()]

    return {
        "hourly_data": hourly,
        "peak_hour": int(peak_hour["hour"]),
        "peak_volume": int(peak_hour["avg_volume"]),
        "quiet_hour": int(quiet_hour["hour"]),
        "quiet_volume": int(quiet_hour["avg_volume"]),
    }


def create_trend_chart(df, location=None):
    """
    Create an interactive Plotly trend chart with moving averages.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    forecast = forecast_traffic_trend(df, location)
    if forecast is None:
        return go.Figure().update_layout(title="No data available")

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=["📈 Historical Trend & Moving Averages", "🔮 Short-term Forecast"],
        row_heights=[0.65, 0.35],
        vertical_spacing=0.12,
    )

    daily_idx = forecast["daily_index"]

    # Historical daily average
    fig.add_trace(go.Scatter(
        x=daily_idx, y=forecast["daily_values"],
        mode="lines", name="Daily Average",
        line=dict(color="rgba(116,185,255,0.3)", width=1),
    ), row=1, col=1)

    # 7-day SMA
    fig.add_trace(go.Scatter(
        x=daily_idx, y=forecast["sma_7"],
        mode="lines", name="7-Day SMA",
        line=dict(color="#74b9ff", width=2),
    ), row=1, col=1)

    # 30-day SMA
    fig.add_trace(go.Scatter(
        x=daily_idx, y=forecast["sma_30"],
        mode="lines", name="30-Day SMA",
        line=dict(color="#a29bfe", width=2),
    ), row=1, col=1)

    # Exponential smoothing
    fig.add_trace(go.Scatter(
        x=daily_idx, y=forecast["ema"],
        mode="lines", name="Exponential Smoothing",
        line=dict(color="#fd79a8", width=2, dash="dash"),
    ), row=1, col=1)

    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast["forecast_hours"], y=forecast["forecast_values"],
        mode="lines+markers", name="Forecast",
        line=dict(color="#55efc4", width=3),
        marker=dict(size=5),
        fill="tozeroy", fillcolor="rgba(85,239,196,0.1)",
    ), row=2, col=1)

    title_loc = location.replace("_", " ") if location else "All Locations"
    fig.update_layout(
        title=f"Traffic Trend Analysis — {title_loc}",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
        height=550,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_xaxes(title_text="Hours Ahead", row=2, col=1)
    fig.update_yaxes(title_text="Avg Volume", row=1, col=1)
    fig.update_yaxes(title_text="Forecast Volume", row=2, col=1)

    return fig


def create_hourly_forecast_chart(df, location=None):
    """
    Create an interactive hourly pattern chart with confidence bands.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    pattern = forecast_hourly_pattern(df, location)
    hourly = pattern["hourly_data"]

    fig = go.Figure()

    # Confidence band (mean ± std)
    upper = hourly["avg_volume"] + hourly["std_volume"]
    lower = (hourly["avg_volume"] - hourly["std_volume"]).clip(lower=0)

    fig.add_trace(go.Scatter(
        x=hourly["hour"], y=upper,
        mode="lines", name="Upper Bound",
        line=dict(width=0), showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=hourly["hour"], y=lower,
        mode="lines", name="Confidence Band",
        line=dict(width=0),
        fill="tonexty", fillcolor="rgba(162,155,254,0.15)",
    ))

    # Main line
    fig.add_trace(go.Scatter(
        x=hourly["hour"], y=hourly["avg_volume"],
        mode="lines+markers", name="Avg Volume",
        line=dict(color="#a29bfe", width=3),
        marker=dict(size=7),
    ))

    # Peak marker
    fig.add_trace(go.Scatter(
        x=[pattern["peak_hour"]], y=[pattern["peak_volume"]],
        mode="markers", name=f"Peak ({pattern['peak_hour']:02d}:00)",
        marker=dict(size=16, color="#fd79a8", symbol="star"),
    ))

    # Quiet marker
    fig.add_trace(go.Scatter(
        x=[pattern["quiet_hour"]], y=[pattern["quiet_volume"]],
        mode="markers", name=f"Quietest ({pattern['quiet_hour']:02d}:00)",
        marker=dict(size=14, color="#55efc4", symbol="diamond"),
    ))

    title_loc = location.replace("_", " ") if location else "All Locations"
    fig.update_layout(
        title=f"Hourly Traffic Pattern — {title_loc}",
        xaxis_title="Hour of Day",
        yaxis_title="Average Traffic Volume",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
        height=400,
    )

    fig.update_xaxes(tick0=0, dtick=1)

    return fig
