"""
Analytics Export module for the Smart Traffic Prediction System — Ultimate Version.
Exports prediction logs and analytics reports to CSV.
"""

import os
import io
from datetime import datetime
import pandas as pd

from src.database import (
    get_prediction_history,
    get_total_predictions,
    get_busiest_hours,
    get_congested_locations,
    get_weather_impact_stats,
)


def export_history_csv():
    """
    Export prediction history to a CSV string (for Streamlit download).

    Returns
    -------
    str — CSV content
    """
    df = get_prediction_history(limit=10000)
    if len(df) == 0:
        return ""
    return df.to_csv(index=False)


def generate_analytics_report():
    """
    Generate a comprehensive analytics summary report.

    Returns
    -------
    str — formatted report text
    """
    total = get_total_predictions()
    if total == 0:
        return "No prediction data available yet."

    # Gather analytics
    busiest = get_busiest_hours()
    congested = get_congested_locations()
    weather = get_weather_impact_stats()
    history = get_prediction_history(limit=10000)

    report_lines = [
        "=" * 65,
        "  SMART TRAFFIC PREDICTION SYSTEM — ANALYTICS REPORT",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 65,
        "",
        f"  Total Predictions Logged: {total:,}",
        "",
    ]

    # Overall congestion breakdown
    if len(history) > 0 and "congestion_level" in history.columns:
        counts = history["congestion_level"].value_counts()
        report_lines.append("  CONGESTION BREAKDOWN")
        report_lines.append("  " + "-" * 40)
        for level in ["Low", "Medium", "High"]:
            c = counts.get(level, 0)
            pct = c / total * 100
            report_lines.append(f"    {level:10s}: {c:>6,}  ({pct:.1f}%)")
        report_lines.append("")

    # Busiest hours
    if len(busiest) > 0:
        report_lines.append("  TOP 5 BUSIEST HOURS")
        report_lines.append("  " + "-" * 40)
        for _, row in busiest.head(5).iterrows():
            report_lines.append(
                f"    {int(row['hour']):02d}:00  —  Avg Volume: {int(row['avg_volume']):,}  "
                f"({int(row['query_count'])} queries)"
            )
        report_lines.append("")

    # Most congested locations
    if len(congested) > 0:
        report_lines.append("  MOST CONGESTED LOCATIONS")
        report_lines.append("  " + "-" * 40)
        for _, row in congested.iterrows():
            report_lines.append(
                f"    {row['location'].replace('_', ' '):20s}  Avg: {int(row['avg_volume']):,}  "
                f"High: {row.get('high_pct', 0):.1f}%"
            )
        report_lines.append("")

    # Weather impact
    if len(weather) > 0:
        report_lines.append("  WEATHER IMPACT ANALYSIS")
        report_lines.append("  " + "-" * 40)
        for _, row in weather.iterrows():
            report_lines.append(
                f"    {row['weather']:10s}  Avg Volume: {int(row['avg_volume']):,}  "
                f"Avg Temp: {row.get('avg_temp', 'N/A')}°F  ({int(row['count'])} records)"
            )
        report_lines.append("")

    report_lines.extend([
        "=" * 65,
        "  End of Report",
        "=" * 65,
    ])

    return "\n".join(report_lines)


def export_analytics_csv():
    """
    Export analytics summary as a CSV string with multiple sections.

    Returns
    -------
    str — CSV content with busiest hours, congested locations, weather impact
    """
    sections = []

    busiest = get_busiest_hours()
    if len(busiest) > 0:
        sections.append("--- Busiest Hours ---")
        sections.append(busiest.to_csv(index=False))

    congested = get_congested_locations()
    if len(congested) > 0:
        sections.append("--- Most Congested Locations ---")
        sections.append(congested.to_csv(index=False))

    weather = get_weather_impact_stats()
    if len(weather) > 0:
        sections.append("--- Weather Impact ---")
        sections.append(weather.to_csv(index=False))

    return "\n".join(sections) if sections else "No analytics data available."
