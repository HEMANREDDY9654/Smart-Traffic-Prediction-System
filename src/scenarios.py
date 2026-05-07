"""
Scenario Simulation module for the Smart Traffic Prediction System.
Allows users to compare traffic predictions under different conditions.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# Pre-built scenario templates
SCENARIO_TEMPLATES = {
    "Clear Weekday Morning": {
        "weather": "Clear",
        "day_of_week": 0,  # Monday
        "hour": 8,
        "temperature": 68.0,
        "holiday": 0,
        "label": "Clear Weekday Morning",
        "icon": "☀️",
    },
    "Rainy Weekend Afternoon": {
        "weather": "Rain",
        "day_of_week": 5,  # Saturday
        "hour": 14,
        "temperature": 55.0,
        "holiday": 0,
        "label": "Rainy Weekend Afternoon",
        "icon": "🌧️",
    },
    "Snowy Holiday Rush": {
        "weather": "Snow",
        "day_of_week": 4,  # Friday
        "hour": 17,
        "temperature": 30.0,
        "holiday": 1,
        "label": "Snowy Holiday Rush",
        "icon": "❄️",
    },
    "Foggy Early Morning": {
        "weather": "Fog",
        "day_of_week": 2,  # Wednesday
        "hour": 6,
        "temperature": 45.0,
        "holiday": 0,
        "label": "Foggy Early Morning",
        "icon": "🌫️",
    },
    "Clear Weekend Night": {
        "weather": "Clear",
        "day_of_week": 6,  # Sunday
        "hour": 22,
        "temperature": 60.0,
        "holiday": 0,
        "label": "Clear Weekend Night",
        "icon": "🌙",
    },
    "Cloudy Weekday Evening": {
        "weather": "Cloudy",
        "day_of_week": 3,  # Thursday
        "hour": 18,
        "temperature": 62.0,
        "holiday": 0,
        "label": "Cloudy Weekday Evening",
        "icon": "☁️",
    },
}

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def simulate_scenarios(predict_func, location, scenario_configs, artifacts):
    """
    Run predictions for multiple scenario configurations.

    Parameters
    ----------
    predict_func : callable — predict_traffic function
    location : str — target location
    scenario_configs : list of dicts — each with weather, day_of_week, hour, temperature, holiday, label
    artifacts : dict — model artifacts

    Returns
    -------
    list of dicts with prediction results + scenario labels
    """
    results = []
    for sc in scenario_configs:
        try:
            pred = predict_func(
                hour=sc["hour"],
                day_of_week=sc["day_of_week"],
                weather=sc["weather"],
                location=location,
                temperature=sc.get("temperature", 65.0),
                holiday=sc.get("holiday", 0),
                artifacts=artifacts,
            )
            results.append({
                "label": sc.get("label", "Scenario"),
                "icon": sc.get("icon", "📌"),
                "hour": sc["hour"],
                "day": DAY_NAMES[sc["day_of_week"]],
                "weather": sc["weather"],
                "temperature": sc.get("temperature", 65.0),
                "holiday": "Yes" if sc.get("holiday", 0) else "No",
                "predicted_volume": pred["predicted_volume"],
                "congestion_level": pred["congestion_level"],
                "traffic_score": pred.get("traffic_score", 50),
                "confidence": pred.get("confidence", 0),
            })
        except Exception as e:
            results.append({
                "label": sc.get("label", "Scenario"),
                "icon": sc.get("icon", "📌"),
                "error": str(e),
            })

    return results


def create_scenario_comparison_chart(results):
    """
    Create a Plotly chart comparing scenario results side-by-side.

    Parameters
    ----------
    results : list of dicts — from simulate_scenarios()

    Returns
    -------
    plotly.graph_objects.Figure
    """
    valid = [r for r in results if "predicted_volume" in r]
    if not valid:
        fig = go.Figure()
        fig.update_layout(title="No scenario data available")
        return fig

    labels = [f"{r['icon']} {r['label']}" for r in valid]
    volumes = [r["predicted_volume"] for r in valid]
    scores = [r.get("traffic_score", 50) for r in valid]
    levels = [r["congestion_level"] for r in valid]

    color_map = {"Low": "#00b894", "Medium": "#fdcb6e", "High": "#e74c3c"}
    colors = [color_map.get(l, "#95a5a6") for l in levels]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Predicted Volume (vehicles/hr)", "Traffic Score (0–100)"],
        horizontal_spacing=0.15,
    )

    # Volume bars
    fig.add_trace(go.Bar(
        x=labels, y=volumes,
        marker_color=colors,
        text=[f"{v:,}" for v in volumes],
        textposition="outside",
        name="Volume",
        showlegend=False,
    ), row=1, col=1)

    # Traffic score bars
    fig.add_trace(go.Bar(
        x=labels, y=scores,
        marker_color=colors,
        text=[f"{s}" for s in scores],
        textposition="outside",
        name="Score",
        showlegend=False,
    ), row=1, col=2)

    fig.update_layout(
        title="🔬 Scenario Comparison",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
        height=420,
        margin=dict(b=120),
    )

    fig.update_xaxes(tickangle=-30)
    fig.update_yaxes(title_text="Vehicles/hr", row=1, col=1)
    fig.update_yaxes(title_text="Score (0–100)", range=[0, 105], row=1, col=2)

    return fig


def create_hourly_scenario_chart(predict_func, location, scenarios, artifacts):
    """
    Create a 24-hour line chart comparing multiple scenarios across all hours.

    Parameters
    ----------
    predict_func : callable
    location : str
    scenarios : list of dicts — scenario configs (only weather, day_of_week, holiday, temperature used)
    artifacts : dict

    Returns
    -------
    plotly.graph_objects.Figure
    """
    fig = go.Figure()
    line_colors = ["#74b9ff", "#fd79a8", "#55efc4", "#fdcb6e", "#a29bfe", "#e17055"]

    for i, sc in enumerate(scenarios[:4]):  # Max 4 scenarios
        volumes = []
        for h in range(24):
            try:
                pred = predict_func(
                    hour=h, day_of_week=sc["day_of_week"], weather=sc["weather"],
                    location=location, temperature=sc.get("temperature", 65.0),
                    holiday=sc.get("holiday", 0), artifacts=artifacts,
                )
                volumes.append(pred["predicted_volume"])
            except Exception:
                volumes.append(0)

        color = line_colors[i % len(line_colors)]
        fig.add_trace(go.Scatter(
            x=list(range(24)), y=volumes,
            mode="lines+markers",
            name=f"{sc.get('icon', '')} {sc.get('label', f'Scenario {i+1}')}",
            line=dict(color=color, width=2.5),
            marker=dict(size=5),
        ))

    fig.update_layout(
        title=f"📊 24-Hour Traffic Comparison — {location.replace('_', ' ')}",
        xaxis_title="Hour of Day",
        yaxis_title="Predicted Volume",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    fig.update_xaxes(tick0=0, dtick=2)
    return fig
