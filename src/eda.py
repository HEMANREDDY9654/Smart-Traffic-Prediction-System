"""
Exploratory Data Analysis module for the Smart Traffic Prediction System.
Generates visualizations to understand traffic patterns.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def set_style():
    """Set a consistent, modern plotting style."""
    sns.set_theme(style="darkgrid", palette="viridis")
    plt.rcParams.update({
        "figure.figsize": (12, 6),
        "font.size": 12,
        "axes.titlesize": 16,
        "axes.labelsize": 13,
    })


def plot_hourly_traffic(df, save_dir="notebooks"):
    """Visualize average traffic volume by hour of day."""
    set_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    hourly = df.groupby("hour")["traffic_volume"].mean()
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.9, 24))

    bars = ax.bar(hourly.index, hourly.values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Traffic Volume")
    ax.set_title("🚗 Average Traffic Volume by Hour of Day")
    ax.set_xticks(range(24))

    # Highlight peak hours
    peak_hour = hourly.idxmax()
    bars[peak_hour].set_edgecolor("red")
    bars[peak_hour].set_linewidth(3)
    ax.annotate(f"Peak: {peak_hour}:00", xy=(peak_hour, hourly[peak_hour]),
                xytext=(peak_hour + 2, hourly[peak_hour] * 1.05),
                arrowprops=dict(arrowstyle="->", color="red"), fontsize=12, color="red")

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(f"{save_dir}/hourly_traffic.png", dpi=150)
    plt.close()
    print(f"[OK] Saved hourly traffic chart to {save_dir}/hourly_traffic.png")


def plot_daily_traffic(df, save_dir="notebooks"):
    """Visualize average traffic volume by day of week."""
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    daily = df.groupby("day_name")["traffic_volume"].mean().reindex(day_order)

    colors = ["#2ecc71" if i < 5 else "#e74c3c" for i in range(7)]
    ax.bar(daily.index, daily.values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Average Traffic Volume")
    ax.set_title("📅 Average Traffic Volume by Day of Week")
    plt.xticks(rotation=45)
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(f"{save_dir}/daily_traffic.png", dpi=150)
    plt.close()
    print(f"[OK] Saved daily traffic chart to {save_dir}/daily_traffic.png")


def plot_weather_impact(df, save_dir="notebooks"):
    """Show traffic volume distribution by weather condition."""
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.boxplot(data=df, x="weather", y="traffic_volume", palette="Set2", ax=ax)
    ax.set_xlabel("Weather Condition")
    ax.set_ylabel("Traffic Volume")
    ax.set_title("🌤️ Traffic Volume by Weather Condition")
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(f"{save_dir}/weather_traffic.png", dpi=150)
    plt.close()
    print(f"[OK] Saved weather impact chart to {save_dir}/weather_traffic.png")


def plot_correlation_heatmap(df, save_dir="notebooks"):
    """Show correlation heatmap of numeric features."""
    set_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    numeric_cols = ["traffic_volume", "temperature", "holiday", "hour",
                    "day_of_week", "month", "is_weekend", "weather_encoded", "location_encoded"]
    available_cols = [c for c in numeric_cols if c in df.columns]
    corr = df[available_cols].corr()

    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, ax=ax, linewidths=0.5)
    ax.set_title("🔗 Feature Correlation Heatmap")
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(f"{save_dir}/correlation_heatmap.png", dpi=150)
    plt.close()
    print(f"[OK] Saved correlation heatmap to {save_dir}/correlation_heatmap.png")


def plot_congestion_distribution(df, save_dir="notebooks"):
    """Show distribution of congestion levels."""
    set_style()
    fig, ax = plt.subplots(figsize=(8, 6))

    level_colors = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
    counts = df["congestion_level"].value_counts()
    counts = counts.reindex(["Low", "Medium", "High"])
    bars = ax.bar(counts.index, counts.values,
                  color=[level_colors[l] for l in counts.index],
                  edgecolor="white", linewidth=0.5)

    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
                f"{val:,}", ha="center", fontsize=12, fontweight="bold")

    ax.set_xlabel("Congestion Level")
    ax.set_ylabel("Count")
    ax.set_title("🚦 Distribution of Congestion Levels")
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(f"{save_dir}/congestion_distribution.png", dpi=150)
    plt.close()
    print(f"[OK] Saved congestion distribution to {save_dir}/congestion_distribution.png")


def identify_peak_hours(df):
    """Identify the top 5 peak traffic hours."""
    hourly = df.groupby("hour")["traffic_volume"].mean().sort_values(ascending=False)
    peak = hourly.head(5)
    print("\nTop 5 Peak Traffic Hours:")
    for hour, vol in peak.items():
        print(f"   {hour:02d}:00 - Average volume: {vol:,.0f}")
    return peak


def run_full_eda(df, save_dir="notebooks"):
    """Run all EDA visualizations."""
    print("\n" + "=" * 60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    plot_hourly_traffic(df, save_dir)
    plot_daily_traffic(df, save_dir)
    plot_weather_impact(df, save_dir)
    plot_correlation_heatmap(df, save_dir)
    plot_congestion_distribution(df, save_dir)
    peak_hours = identify_peak_hours(df)

    print(f"\n[OK] All EDA charts saved to {save_dir}/")
    return peak_hours


if __name__ == "__main__":
    from data_processing import full_pipeline
    df, _, _ = full_pipeline()
    run_full_eda(df)
