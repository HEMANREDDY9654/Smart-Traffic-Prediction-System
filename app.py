"""
🚦 Smart Traffic Prediction System — Ultimate Version Dashboard
Interactive Streamlit dashboard with tabs, map, route suggestions, forecasting,
scenario simulation, smart recommendations, feature impact, email alerts,
analytics export, auto-refresh, and database logging.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
import sys
import time
import io
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# Add project root to path
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.data_processing import full_pipeline, prepare_features
from src.predict import predict_traffic, load_model_artifacts, WEATHER_OPTIONS, LOCATION_OPTIONS
from src.database import log_prediction, get_prediction_history, get_total_predictions
from src.database import get_busiest_hours, get_congested_locations, get_weather_impact_stats, clear_history
from src.map_utils import create_congestion_map, get_all_location_predictions, LOCATIONS
from src.routes import get_alternate_routes, format_route_recommendation
from src.api_services import fetch_live_weather, check_api_status, get_weather_for_location
from src.forecasting import create_trend_chart, create_hourly_forecast_chart, forecast_traffic_trend, forecast_hourly_pattern
from src.alerts import send_congestion_alert, is_email_configured, get_alert_status
from src.export import export_history_csv, generate_analytics_report, export_analytics_csv
from src.recommendations import find_best_travel_time, generate_smart_tips, get_time_category
from src.scenarios import (
    SCENARIO_TEMPLATES, simulate_scenarios, create_scenario_comparison_chart,
    create_hourly_scenario_chart, DAY_NAMES,
)

# ───────────────────────────── Page Config ─────────────────────────────
st.set_page_config(
    page_title="🚦 Smart Traffic Prediction — Ultimate",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ───────────────────────────── Custom CSS ──────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    .main { font-family: 'Inter', sans-serif; }

    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #141428 40%, #1a1a3e 100%);
    }

    .metric-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.06), rgba(255,255,255,0.02));
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        backdrop-filter: blur(20px);
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 40px rgba(0,0,0,0.4);
        border-color: rgba(162,155,254,0.3);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 8px 0;
    }
    .metric-label {
        font-size: 0.8rem;
        color: rgba(255,255,255,0.5);
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }

    .congestion-badge {
        display: inline-block;
        padding: 6px 20px;
        border-radius: 50px;
        font-weight: 700;
        font-size: 1rem;
        letter-spacing: 1px;
    }
    .congestion-low { background: linear-gradient(135deg, #00b894, #00cec9); color: #fff; }
    .congestion-medium { background: linear-gradient(135deg, #fdcb6e, #e17055); color: #fff; }
    .congestion-high { background: linear-gradient(135deg, #e74c3c, #c0392b); color: #fff; }

    .header-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #74b9ff, #a29bfe, #fd79a8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2px;
    }
    .header-sub {
        text-align: center;
        color: rgba(255,255,255,0.4);
        font-size: 0.9rem;
        margin-bottom: 10px;
    }

    .section-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #a29bfe;
        margin: 20px 0 10px 0;
        padding-bottom: 6px;
        border-bottom: 2px solid rgba(162,155,254,0.25);
    }

    .route-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 14px;
        margin: 6px 0;
    }
    .route-good { border-left: 4px solid #00b894; }
    .route-ok   { border-left: 4px solid #fdcb6e; }
    .route-bad  { border-left: 4px solid #e74c3c; }

    .alert-box {
        border-radius: 12px;
        padding: 16px;
        margin: 10px 0;
        font-size: 0.95rem;
    }
    .alert-high {
        background: rgba(231,76,60,0.15);
        border: 1px solid rgba(231,76,60,0.4);
        color: #e74c3c;
    }
    .alert-ok {
        background: rgba(0,184,148,0.1);
        border: 1px solid rgba(0,184,148,0.3);
        color: #00b894;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #141428 0%, #0a0a1a 100%);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.04);
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
    }

    .log-stat {
        background: rgba(162,155,254,0.08);
        border: 1px solid rgba(162,155,254,0.2);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }

    .forecast-stat {
        background: rgba(85,239,196,0.08);
        border: 1px solid rgba(85,239,196,0.2);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }

    .data-panel {
        background: linear-gradient(135deg, rgba(116,185,255,0.08), rgba(162,155,254,0.05));
        border: 1px solid rgba(116,185,255,0.2);
        border-radius: 14px;
        padding: 18px;
        text-align: center;
    }

    .tip-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 12px 16px;
        margin: 5px 0;
        font-size: 0.92rem;
        line-height: 1.5;
    }

    .score-gauge {
        position: relative;
        width: 100%;
        height: 12px;
        background: linear-gradient(90deg, #00b894, #fdcb6e, #e74c3c);
        border-radius: 6px;
        margin: 12px 0 4px 0;
    }
    .score-marker {
        position: absolute;
        top: -4px;
        width: 20px;
        height: 20px;
        background: #fff;
        border-radius: 50%;
        border: 3px solid #141428;
        transform: translateX(-50%);
    }

    .scenario-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 14px;
        padding: 16px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .scenario-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)


# ───────────────────────────── Data Loading ─────────────────────────────
@st.cache_data(ttl=3600)
def load_data():
    df, encoders, thresholds = full_pipeline()
    return df, encoders, thresholds

@st.cache_resource
def load_artifacts():
    return load_model_artifacts()

@st.cache_data
def load_model_results():
    return joblib.load("models/model_results.pkl")


# ───────────────────────────── Header ──────────────────────────────────
st.markdown('<div class="header-title">🚦 Smart Traffic Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="header-sub">Ultimate Version • AI-Powered Forecasting • Real-Time Insights • Route Optimization</div>', unsafe_allow_html=True)

# Pre-flight checks — auto-setup for cloud deployment
if not os.path.exists("data/traffic_data.csv"):
    with st.spinner("📊 First run detected — generating dataset..."):
        from generate_data import generate_traffic_data
        generate_traffic_data()

if not os.path.exists("models/random_forest.pkl"):
    with st.spinner("🤖 Training ML models (one-time setup, ~2 min)..."):
        from src.train_models import train_all_models
        train_all_models()

# Load everything
df, encoders, thresholds = load_data()
artifacts = load_artifacts()
model_results = load_model_results()

# ───────────────────────────── Sidebar ─────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Prediction Controls")
    st.markdown("---")

    # Smart defaults: use current time and day
    now = datetime.now()
    default_hour = now.hour
    default_day_idx = now.weekday()  # 0=Monday .. 6=Sunday

    hour = st.slider("🕐 Hour of Day", 0, 23, default_hour)
    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_selected = st.selectbox("📅 Day of Week", day_names, index=default_day_idx)
    day_of_week = day_names.index(day_selected)

    weather = st.selectbox("🌤️ Weather", WEATHER_OPTIONS, index=0)
    location = st.selectbox("📍 Location", LOCATION_OPTIONS, index=1)
    temperature = st.slider("🌡️ Temperature (°F)", 0, 110, 65)
    holiday = st.checkbox("🎉 Holiday?", value=False)

    st.markdown("---")

    # Live weather toggle
    use_live_weather = st.checkbox("🌐 Use Live Weather", value=False,
                                   help="Fetch current weather from OpenWeatherMap API")
    live_weather_data = None
    if use_live_weather:
        loc_info = LOCATIONS.get(location, {})
        live_weather_data = fetch_live_weather(loc_info.get("lat", 40.7128),
                                                loc_info.get("lng", -74.0060))
        if live_weather_data:
            weather = live_weather_data["weather"]
            temperature = live_weather_data["temperature"]
            st.success(f"🌐 {live_weather_data['source']}")
            st.caption(f"{live_weather_data['description']} • {temperature}°F")
        else:
            st.warning("⚠️ No API key. Add OPENWEATHER_API_KEY to .env")

    st.markdown("---")

    # Auto-refresh toggle
    auto_refresh = st.checkbox("🔄 Auto-Refresh (60s)", value=False,
                               help="Automatically refresh predictions every 60 seconds")

    # Email alerts toggle
    enable_email_alerts = st.checkbox("📧 Email Alerts", value=False,
                                      help="Send email when High congestion detected")
    if enable_email_alerts:
        alert_status = get_alert_status()
        if alert_status["configured"]:
            st.caption(f"✅ Email: {alert_status['email_to']}")
        else:
            st.warning("⚠️ Configure SMTP settings in .env")

    st.markdown("---")

    # API Status
    with st.expander("🔌 API Status"):
        api_status = check_api_status()
        for api, info in api_status.items():
            icon = "✅" if info["configured"] else "❌"
            st.caption(f"{icon} {api}: {info['key_hint']}")

    st.markdown("---")
    st.caption(f"📊 Dataset: {len(df):,} records")
    st.caption(f"📝 Predictions logged: {get_total_predictions()}")


# ───────────────────────────── Run Prediction ──────────────────────────
try:
    result = predict_traffic(
        hour=hour, day_of_week=day_of_week, weather=weather,
        location=location, temperature=float(temperature),
        holiday=int(holiday), artifacts=artifacts,
    )
    result["weather_source"] = live_weather_data["source"] if live_weather_data else "Manual Input"
except Exception as e:
    st.error(f"⚠️ Prediction failed: {e}. Please check your inputs and try again.")
    st.stop()

# Log prediction to database
log_prediction(result)

# Send email alert if enabled and congestion is high
if enable_email_alerts and result["congestion_level"] == "High":
    if "alert_sent" not in st.session_state:
        st.session_state["alert_sent"] = set()
    alert_key = f"{location}_{hour}_{day_of_week}"
    if alert_key not in st.session_state["alert_sent"]:
        alert_result = send_congestion_alert(
            location=location,
            congestion_level=result["congestion_level"],
            volume=result["predicted_volume"],
            weather=weather,
            hour=str(hour),
            day=day_selected,
        )
        st.session_state["alert_sent"].add(alert_key)
        if alert_result["success"]:
            st.toast("📧 Alert email sent!", icon="✅")

# Get predictions for all locations (for map and routes)
all_preds = get_all_location_predictions(
    predict_traffic, hour, day_of_week, weather, float(temperature), int(holiday), artifacts
)

# Get smart recommendations
best_times, all_hourly = find_best_travel_time(
    predict_traffic, location, day_of_week, weather,
    float(temperature), int(holiday), artifacts, top_n=3,
)
smart_tips = generate_smart_tips(result, best_times)

# ───────────────────────────── Tabs ────────────────────────────────────
tab_predict, tab_analytics, tab_scenarios, tab_forecast, tab_models, tab_logs, tab_about = st.tabs([
    "🔮 Predict", "📊 Analytics", "🔬 Scenarios", "📈 Forecast", "🤖 Models", "📋 Logs", "ℹ️ About"
])


# ═══════════════════════════════════════════════════════════════════════
#  TAB 1: PREDICT
# ═══════════════════════════════════════════════════════════════════════
with tab_predict:
    # ── Top Metrics (6 cards) ──
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    congestion = result["congestion_level"]
    badge_class = f"congestion-{congestion.lower()}"
    confidence = result.get("confidence", 0)
    traffic_score = result.get("traffic_score", 50)
    conf_color = "#00b894" if confidence >= 75 else "#fdcb6e" if confidence >= 50 else "#e74c3c"
    score_color = "#00b894" if traffic_score <= 33 else "#fdcb6e" if traffic_score <= 66 else "#e74c3c"

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Predicted Volume</div>
            <div class="metric-value" style="color:#74b9ff;">{result['predicted_volume']:,}</div>
            <div style="color:rgba(255,255,255,0.4);">vehicles / hour</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Congestion Level</div>
            <div style="margin:12px 0;">
                <span class="congestion-badge {badge_class}">{congestion}</span>
            </div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Traffic Score</div>
            <div class="metric-value" style="color:{score_color};">{traffic_score}</div>
            <div class="score-gauge"><div class="score-marker" style="left:{traffic_score}%;"></div></div>
            <div style="color:rgba(255,255,255,0.35);font-size:0.75rem;">0 = empty · 100 = gridlock</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Confidence</div>
            <div class="metric-value" style="color:{conf_color};">{confidence}%</div>
            <div style="color:rgba(255,255,255,0.4);">prediction certainty</div>
        </div>""", unsafe_allow_html=True)
    with col5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Model Used</div>
            <div class="metric-value" style="color:#a29bfe;font-size:1.3rem;">{result['model_used']}</div>
            <div style="color:rgba(255,255,255,0.4);">best performing</div>
        </div>""", unsafe_allow_html=True)
    with col6:
        best_r2 = model_results[result["model_used"]]["r2"]
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Model Accuracy</div>
            <div class="metric-value" style="color:#55efc4;">{best_r2:.4f}</div>
            <div style="color:rgba(255,255,255,0.4);">R² score</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Alert ──
    if congestion == "High":
        st.markdown(f"""
        <div class="alert-box alert-high">
            🚨 <b>HIGH CONGESTION ALERT</b> — Heavy traffic predicted at
            <b>{location.replace('_',' ')}</b> at <b>{hour:02d}:00 {day_selected}</b>.
            Estimated {result['predicted_volume']:,} vehicles/hr ({confidence}% confidence).
            Traffic Score: {traffic_score}/100. See alternate routes below.
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="alert-box alert-ok">
            ✅ Traffic at <b>{location.replace('_',' ')}</b> is <b>{congestion}</b> —
            {result['predicted_volume']:,} vehicles/hr at {hour:02d}:00 {day_selected}
            ({confidence}% confidence). Traffic Score: {traffic_score}/100.
        </div>""", unsafe_allow_html=True)

    # ── Download Current Prediction ──
    pred_csv_data = pd.DataFrame([{
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Hour": hour, "Day": day_selected, "Weather": weather,
        "Location": location, "Temperature_F": temperature,
        "Holiday": "Yes" if holiday else "No",
        "Predicted_Volume": result["predicted_volume"],
        "Congestion_Level": result["congestion_level"],
        "Traffic_Score": result.get("traffic_score", ""),
        "Confidence_Pct": result.get("confidence", ""),
        "Model_Used": result["model_used"],
    }])
    csv_buf = io.StringIO()
    pred_csv_data.to_csv(csv_buf, index=False)
    st.download_button(
        "📥 Download This Prediction (CSV)",
        csv_buf.getvalue(),
        file_name=f"prediction_{location}_{hour:02d}h.csv",
        mime="text/csv",
        key="download_current_prediction",
    )

    # ── Map + Routes + Recommendations ──
    map_col, route_col = st.columns([3, 2])

    with map_col:
        st.markdown('<div class="section-title">🗺️ City Congestion Map</div>', unsafe_allow_html=True)
        try:
            from streamlit_folium import st_folium
            m = create_congestion_map(
                selected_location=location,
                congestion_level=congestion,
                predicted_volume=result["predicted_volume"],
                all_predictions=all_preds,
            )
            st_folium(m, width=None, height=420, returned_objects=[])
        except ImportError:
            st.info("📦 Install `streamlit-folium` for map: `pip install streamlit-folium`")
            st.map(pd.DataFrame([
                {"lat": v["lat"], "lon": v["lng"]}
                for v in LOCATIONS.values()
            ]))

    with route_col:
        st.markdown('<div class="section-title">🔀 Route Suggestions</div>', unsafe_allow_html=True)
        suggestions = get_alternate_routes(location, all_preds)
        recommendation = format_route_recommendation(location, congestion, suggestions)
        st.markdown(recommendation)

        for s in suggestions[:5]:
            if s["congestion"] == "Low":
                card_class = "route-good"
            elif s["congestion"] == "Medium":
                card_class = "route-ok"
            else:
                card_class = "route-bad"

            badge_c = f"congestion-{s['congestion'].lower()}"
            reduction_html = ""
            if s["is_better"]:
                reduction_html = f'<br><span style="color:#00b894; font-size:0.8rem;">↓ {s["pct_reduction"]}% less</span>'

            st.markdown(f"""<div class="route-card {card_class}">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <b style="font-size:1rem;">📍 {s['display_name']}</b><br>
                        <span style="color:rgba(255,255,255,0.5); font-size:0.85rem;">
                            {s['volume']:,} vehicles/hr
                        </span>
                    </div>
                    <div style="text-align:right;">
                        <span class="congestion-badge {badge_c}" style="font-size:0.75rem; padding:4px 12px;">
                            {s['congestion']}
                        </span>
                        {reduction_html}
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

    # ── Smart Recommendations + Feature Impact + Data Summary ──
    rec_col, impact_col, data_col = st.columns([2, 2, 1])

    with rec_col:
        st.markdown('<div class="section-title">💡 Smart Recommendations</div>', unsafe_allow_html=True)

        # Best travel times
        if best_times:
            st.markdown("**🕐 Best Times to Travel Today:**")
            for i, bt in enumerate(best_times):
                medal = ["🥇", "🥈", "🥉"][i] if i < 3 else "📌"
                period = get_time_category(bt["hour"])
                bt_badge = f"congestion-{bt['congestion'].lower()}"
                st.markdown(f"""<div class="tip-card">
                    {medal} <b>{bt['hour_label']}</b> — {period}<br>
                    <span style="color:rgba(255,255,255,0.5);">{bt['volume']:,} vehicles/hr</span>
                    <span class="congestion-badge {bt_badge}" style="font-size:0.65rem; padding:2px 8px; margin-left:8px;">{bt['congestion']}</span>
                </div>""", unsafe_allow_html=True)

        # Tips
        st.markdown("")
        for tip in smart_tips:
            st.markdown(f'<div class="tip-card">{tip}</div>', unsafe_allow_html=True)

    with impact_col:
        st.markdown('<div class="section-title">📋 Feature Impact Breakdown</div>', unsafe_allow_html=True)
        impacts = result.get("feature_impacts", {})
        if impacts:
            sorted_impacts = sorted(impacts.items(), key=lambda x: -x[1])
            feat_names = [f[0] for f in sorted_impacts]
            feat_pcts = [f[1] for f in sorted_impacts]
            impact_colors = ["#a29bfe" if p >= 15 else "#74b9ff" if p >= 8 else "#636e72" for p in feat_pcts]

            fig_impact = go.Figure(go.Bar(
                x=feat_pcts, y=feat_names,
                orientation="h",
                marker_color=impact_colors,
                text=[f"{p:.1f}%" for p in feat_pcts],
                textposition="outside",
            ))
            fig_impact.update_layout(
                title="What Drove This Prediction?",
                xaxis_title="Impact (%)",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", size=12),
                height=320,
                margin=dict(l=110, r=50, t=40, b=30),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_impact, use_container_width=True)
        else:
            st.info("Feature impacts not available for this model.")

    with data_col:
        st.markdown('<div class="section-title">📊 Data Summary</div>', unsafe_allow_html=True)

        avg_traffic = int(df["traffic_volume"].mean())
        peak_hr = int(df.groupby("hour")["traffic_volume"].mean().idxmax())
        top_loc = df.groupby("location")["traffic_volume"].mean().idxmax().replace("_", " ")

        st.markdown(f"""
        <div class="data-panel">
            <div class="metric-label">Total Records</div>
            <div class="metric-value" style="color:#74b9ff;font-size:1.6rem;">{len(df):,}</div>
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="data-panel" style="margin-top:10px;">
            <div class="metric-label">Avg Traffic</div>
            <div class="metric-value" style="color:#a29bfe;font-size:1.6rem;">{avg_traffic:,}</div>
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="data-panel" style="margin-top:10px;">
            <div class="metric-label">Peak Hour</div>
            <div class="metric-value" style="color:#fd79a8;font-size:1.6rem;">{peak_hr:02d}:00</div>
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="data-panel" style="margin-top:10px;">
            <div class="metric-label">Busiest Spot</div>
            <div style="color:#55efc4;font-size:1rem;font-weight:600;margin-top:6px;">{top_loc}</div>
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════
#  TAB 2: ANALYTICS
# ═══════════════════════════════════════════════════════════════════════
with tab_analytics:
    st.markdown('<div class="section-title">📊 Traffic Patterns Analysis</div>', unsafe_allow_html=True)

    ac1, ac2 = st.columns(2)
    with ac1:
        hourly = df.groupby("hour")["traffic_volume"].mean().reset_index()
        fig_h = px.bar(hourly, x="hour", y="traffic_volume",
                       title="Average Traffic Volume by Hour",
                       color="traffic_volume", color_continuous_scale="Turbo",
                       labels={"hour": "Hour", "traffic_volume": "Avg Volume"})
        fig_h.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter"),
                            coloraxis_showscale=False, height=380)
        fig_h.add_vline(x=hour, line_dash="dash", line_color="#fd79a8",
                        annotation_text=f"Selected: {hour}:00")
        st.plotly_chart(fig_h, use_container_width=True)

    with ac2:
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        daily = df.groupby("day_name")["traffic_volume"].mean().reindex(day_order).reset_index()
        daily.columns = ["day", "volume"]
        colors_d = ["#74b9ff" if d != day_selected else "#fd79a8" for d in day_order]
        fig_d = go.Figure(data=[go.Bar(x=daily["day"], y=daily["volume"], marker_color=colors_d)])
        fig_d.update_layout(title="Average Traffic by Day", template="plotly_dark",
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(family="Inter"), height=380)
        st.plotly_chart(fig_d, use_container_width=True)

    ac3, ac4 = st.columns(2)
    with ac3:
        w_avg = df.groupby("weather")["traffic_volume"].mean().sort_values(ascending=True).reset_index()
        fig_w = px.bar(w_avg, x="traffic_volume", y="weather", orientation="h",
                       title="Weather Impact on Traffic", color="traffic_volume",
                       color_continuous_scale="Viridis")
        fig_w.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter"),
                            coloraxis_showscale=False, height=380)
        st.plotly_chart(fig_w, use_container_width=True)

    with ac4:
        cong = df["congestion_level"].value_counts()
        fig_do = go.Figure(data=[go.Pie(
            labels=cong.index, values=cong.values, hole=0.55,
            marker=dict(colors=["#00b894", "#fdcb6e", "#e74c3c"]),
            textinfo="label+percent", textfont=dict(size=13))])
        fig_do.update_layout(title="Congestion Distribution", template="plotly_dark",
                             paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                             font=dict(family="Inter"), height=380, showlegend=False)
        st.plotly_chart(fig_do, use_container_width=True)

    # Peak hours + Heatmap
    pk1, pk2 = st.columns([2, 1])
    with pk1:
        hourly_f = df.groupby("hour")["traffic_volume"].agg(["mean", "std"]).reset_index()
        fig_pk = go.Figure()
        fig_pk.add_trace(go.Scatter(x=hourly_f["hour"], y=hourly_f["mean"],
                                    mode="lines+markers", name="Avg Volume",
                                    line=dict(color="#a29bfe", width=3), marker=dict(size=7),
                                    fill="tozeroy", fillcolor="rgba(162,155,254,0.12)"))
        top5 = hourly_f.nlargest(5, "mean")
        fig_pk.add_trace(go.Scatter(x=top5["hour"], y=top5["mean"],
                                    mode="markers", name="Peak",
                                    marker=dict(size=14, color="#fd79a8", symbol="star")))
        fig_pk.update_layout(title="Hourly Trend + Peak Hours", template="plotly_dark",
                             paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                             font=dict(family="Inter"), height=330)
        st.plotly_chart(fig_pk, use_container_width=True)

    with pk2:
        st.markdown("#### ⭐ Top 5 Peak Hours")
        for _, row in top5.iterrows():
            hv = int(row["hour"])
            vol = int(row["mean"])
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.04); border-radius:10px; padding:8px 14px;
                        margin:5px 0; border-left:3px solid #fd79a8;">
                <b style="color:#fd79a8;">{hv:02d}:00</b>
                <span style="color:rgba(255,255,255,0.5); float:right;">{vol:,}</span>
            </div>""", unsafe_allow_html=True)

    # Location heatmap
    st.markdown('<div class="section-title">📍 Location × Hour Heatmap</div>', unsafe_allow_html=True)
    pivot = df.pivot_table(values="traffic_volume", index="location", columns="hour", aggfunc="mean")
    fig_hm = px.imshow(pivot, color_continuous_scale="Inferno",
                       labels=dict(x="Hour", y="Location", color="Avg Volume"),
                       title="Traffic Volume Heatmap")
    fig_hm.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                         plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter"), height=350)
    st.plotly_chart(fig_hm, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════
#  TAB 3: SCENARIOS
# ═══════════════════════════════════════════════════════════════════════
with tab_scenarios:
    st.markdown('<div class="section-title">🔬 Scenario Simulation Mode</div>', unsafe_allow_html=True)
    st.markdown("Compare how traffic predictions change under different conditions.")

    # Pre-built templates
    st.markdown("#### 📦 Quick-Select Scenarios")
    template_names = list(SCENARIO_TEMPLATES.keys())

    sc_cols = st.columns(3)
    selected_scenarios = []
    for i, name in enumerate(template_names):
        with sc_cols[i % 3]:
            if st.checkbox(f"{SCENARIO_TEMPLATES[name]['icon']} {name}", value=(i < 3), key=f"sc_{i}"):
                selected_scenarios.append(SCENARIO_TEMPLATES[name])

    st.markdown("---")

    # Custom scenario builder
    with st.expander("🛠️ Build Custom Scenario"):
        cc1, cc2, cc3, cc4 = st.columns(4)
        with cc1:
            custom_weather = st.selectbox("Weather", WEATHER_OPTIONS, key="cust_weather")
        with cc2:
            custom_day = st.selectbox("Day", day_names, key="cust_day")
        with cc3:
            custom_hour = st.slider("Hour", 0, 23, 12, key="cust_hour")
        with cc4:
            custom_temp = st.slider("Temp (°F)", 0, 110, 65, key="cust_temp")

        custom_holiday = st.checkbox("Holiday?", key="cust_holiday")

        if st.button("➕ Add Custom Scenario", type="primary"):
            selected_scenarios.append({
                "weather": custom_weather,
                "day_of_week": day_names.index(custom_day),
                "hour": custom_hour,
                "temperature": float(custom_temp),
                "holiday": int(custom_holiday),
                "label": f"{custom_weather} {custom_day} {custom_hour:02d}:00",
                "icon": "🎯",
            })

    if selected_scenarios:
        # Run simulations
        sim_results = simulate_scenarios(predict_traffic, location, selected_scenarios, artifacts)

        # Comparison chart
        fig_compare = create_scenario_comparison_chart(sim_results)
        st.plotly_chart(fig_compare, use_container_width=True)

        # Results table
        valid_results = [r for r in sim_results if "predicted_volume" in r]
        if valid_results:
            st.markdown("#### 📋 Detailed Comparison")
            detail_cols = st.columns(min(len(valid_results), 4))
            for i, r in enumerate(valid_results[:4]):
                sc_color = {"Low": "#00b894", "Medium": "#fdcb6e", "High": "#e74c3c"}.get(r["congestion_level"], "#888")
                with detail_cols[i]:
                    st.markdown(f"""<div class="scenario-card">
                        <div style="font-size:1.8rem;">{r['icon']}</div>
                        <div style="font-weight:600;margin:6px 0;font-size:0.9rem;">{r['label']}</div>
                        <div style="color:rgba(255,255,255,0.5);font-size:0.8rem;">
                            {r['day']} • {r['weather']} • {r['temperature']}°F
                        </div>
                        <div class="metric-value" style="color:#74b9ff;font-size:1.8rem;">{r['predicted_volume']:,}</div>
                        <div style="color:rgba(255,255,255,0.4);font-size:0.75rem;">vehicles/hr</div>
                        <div style="margin:8px 0;">
                            <span class="congestion-badge congestion-{r['congestion_level'].lower()}" style="font-size:0.75rem;padding:4px 12px;">
                                {r['congestion_level']}
                            </span>
                        </div>
                        <div style="color:{sc_color};font-size:1.2rem;font-weight:700;">Score: {r['traffic_score']}/100</div>
                    </div>""", unsafe_allow_html=True)

        # 24-hour comparison chart
        if len(selected_scenarios) >= 2:
            st.markdown('<div class="section-title">📊 24-Hour Comparison</div>', unsafe_allow_html=True)
            fig_24h = create_hourly_scenario_chart(
                predict_traffic, location, selected_scenarios[:4], artifacts
            )
            st.plotly_chart(fig_24h, use_container_width=True)
    else:
        st.info("Select at least one scenario above to start simulating.")


# ═══════════════════════════════════════════════════════════════════════
#  TAB 4: FORECAST
# ═══════════════════════════════════════════════════════════════════════
with tab_forecast:
    st.markdown('<div class="section-title">📈 Trend Forecasting & Analysis</div>', unsafe_allow_html=True)

    # Location selector for forecast
    forecast_loc = st.selectbox("📍 Forecast Location", ["All Locations"] + LOCATION_OPTIONS,
                                 index=0, key="forecast_location")
    loc_filter = None if forecast_loc == "All Locations" else forecast_loc

    # Forecast stats
    trend = forecast_traffic_trend(df, loc_filter)
    pattern = forecast_hourly_pattern(df, loc_filter)

    if trend:
        fs1, fs2, fs3, fs4 = st.columns(4)
        with fs1:
            st.markdown(f"""
            <div class="forecast-stat">
                <div class="metric-label">Trend Direction</div>
                <div class="metric-value" style="color:#55efc4;font-size:1.5rem;">{trend['trend_direction']}</div>
            </div>""", unsafe_allow_html=True)
        with fs2:
            st.markdown(f"""
            <div class="forecast-stat">
                <div class="metric-label">Daily Trend</div>
                <div class="metric-value" style="color:#74b9ff;">{trend['trend_value']:+.1f}</div>
                <div style="color:rgba(255,255,255,0.4);">vehicles/day</div>
            </div>""", unsafe_allow_html=True)
        with fs3:
            st.markdown(f"""
            <div class="forecast-stat">
                <div class="metric-label">Peak Hour</div>
                <div class="metric-value" style="color:#fd79a8;">{pattern['peak_hour']:02d}:00</div>
                <div style="color:rgba(255,255,255,0.4);">{pattern['peak_volume']:,} avg</div>
            </div>""", unsafe_allow_html=True)
        with fs4:
            st.markdown(f"""
            <div class="forecast-stat">
                <div class="metric-label">Quietest Hour</div>
                <div class="metric-value" style="color:#55efc4;">{pattern['quiet_hour']:02d}:00</div>
                <div style="color:rgba(255,255,255,0.4);">{pattern['quiet_volume']:,} avg</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

    # Trend chart with moving averages
    fig_trend = create_trend_chart(df, loc_filter)
    st.plotly_chart(fig_trend, use_container_width=True)

    # Hourly forecast pattern
    fig_hourly = create_hourly_forecast_chart(df, loc_filter)
    st.plotly_chart(fig_hourly, use_container_width=True)

    # 24-hour forecast table
    if trend:
        with st.expander("📋 24-Hour Forecast Values"):
            fc_df = pd.DataFrame({
                "Hour Ahead": trend["forecast_hours"],
                "Forecasted Volume": trend["forecast_values"],
            })
            st.dataframe(fc_df, use_container_width=True, height=300)


# ═══════════════════════════════════════════════════════════════════════
#  TAB 5: MODELS
# ═══════════════════════════════════════════════════════════════════════
with tab_models:
    st.markdown('<div class="section-title">🤖 Model Performance Comparison</div>', unsafe_allow_html=True)

    mc1, mc2 = st.columns([3, 2])
    with mc1:
        mnames = list(model_results.keys())
        colors_m = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"][:len(mnames)]
        fig_mc = make_subplots(rows=1, cols=3,
                               subplot_titles=["RMSE ↓", "MAE ↓", "R² Score ↑"])
        fig_mc.add_trace(go.Bar(x=mnames, y=[model_results[n]["rmse"] for n in mnames],
                                marker_color=colors_m, name="RMSE"), row=1, col=1)
        fig_mc.add_trace(go.Bar(x=mnames, y=[model_results[n]["mae"] for n in mnames],
                                marker_color=colors_m, name="MAE"), row=1, col=2)
        fig_mc.add_trace(go.Bar(x=mnames, y=[model_results[n]["r2"] for n in mnames],
                                marker_color=colors_m, name="R²"), row=1, col=3)
        fig_mc.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                             plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter"),
                             showlegend=False, height=370)
        st.plotly_chart(fig_mc, use_container_width=True)

    with mc2:
        st.markdown("#### 📋 Detailed Metrics")
        mdf = pd.DataFrame(model_results).T
        mdf.columns = ["RMSE", "MAE", "R² Score"]
        mdf = mdf.round(4)
        st.dataframe(
            mdf.style.highlight_min(subset=["RMSE", "MAE"], color="rgba(46,204,113,0.3)")
                     .highlight_max(subset=["R² Score"], color="rgba(46,204,113,0.3)"),
            use_container_width=True, height=200,
        )
        best_model = max(model_results, key=lambda k: model_results[k]["r2"])
        st.success(f"🏆 **Best**: {best_model} — R² = {model_results[best_model]['r2']:.4f}")

    # Feature importance (for Random Forest)
    st.markdown('<div class="section-title">🌳 Feature Importance (Random Forest)</div>', unsafe_allow_html=True)
    try:
        rf_model = joblib.load("models/random_forest.pkl")
        feat_cols = joblib.load("models/feature_columns.pkl")
        importances = rf_model.feature_importances_
        fi_df = pd.DataFrame({"Feature": feat_cols, "Importance": importances}).sort_values("Importance", ascending=True)
        fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                        color="Importance", color_continuous_scale="Viridis")
        fig_fi.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                             plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter"),
                             coloraxis_showscale=False, height=350)
        st.plotly_chart(fig_fi, use_container_width=True)
    except Exception:
        st.info("Feature importance not available.")

    # Gradient Boosting feature importance
    try:
        gb_model = joblib.load("models/gradient_boosting.pkl")
        feat_cols = joblib.load("models/feature_columns.pkl")
        gb_importances = gb_model.feature_importances_
        st.markdown('<div class="section-title">📊 Feature Importance (Gradient Boosting)</div>', unsafe_allow_html=True)
        gb_fi_df = pd.DataFrame({"Feature": feat_cols, "Importance": gb_importances}).sort_values("Importance", ascending=True)
        fig_gb_fi = px.bar(gb_fi_df, x="Importance", y="Feature", orientation="h",
                           color="Importance", color_continuous_scale="Magma")
        fig_gb_fi.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter"),
                                coloraxis_showscale=False, height=350)
        st.plotly_chart(fig_gb_fi, use_container_width=True)
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════
#  TAB 6: LOGS
# ═══════════════════════════════════════════════════════════════════════
with tab_logs:
    st.markdown('<div class="section-title">📋 Prediction History & Analytics</div>', unsafe_allow_html=True)

    total = get_total_predictions()

    ls1, ls2, ls3 = st.columns(3)
    with ls1:
        st.markdown(f"""
        <div class="log-stat">
            <div class="metric-label">Total Predictions</div>
            <div class="metric-value" style="color:#74b9ff;">{total}</div>
        </div>""", unsafe_allow_html=True)
    with ls2:
        busiest = get_busiest_hours()
        top_hr = f"{int(busiest.iloc[0]['hour']):02d}:00" if len(busiest) > 0 else "N/A"
        st.markdown(f"""
        <div class="log-stat">
            <div class="metric-label">Most Queried Hour</div>
            <div class="metric-value" style="color:#fdcb6e;">{top_hr}</div>
        </div>""", unsafe_allow_html=True)
    with ls3:
        cong_locs = get_congested_locations()
        top_loc = cong_locs.iloc[0]["location"].replace("_", " ") if len(cong_locs) > 0 else "N/A"
        st.markdown(f"""
        <div class="log-stat">
            <div class="metric-label">Most Congested Location</div>
            <div class="metric-value" style="color:#e74c3c; font-size:1.2rem;">{top_loc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Export buttons
    exp1, exp2, exp3 = st.columns(3)
    with exp1:
        csv_data = export_history_csv()
        if csv_data:
            st.download_button(
                "📥 Export History (CSV)", csv_data,
                file_name="prediction_history.csv", mime="text/csv",
            )
    with exp2:
        report = generate_analytics_report()
        if report and "No prediction data" not in report:
            st.download_button(
                "📄 Analytics Report", report,
                file_name="analytics_report.txt", mime="text/plain",
            )
    with exp3:
        analytics_csv = export_analytics_csv()
        if analytics_csv and "No analytics" not in analytics_csv:
            st.download_button(
                "📊 Analytics (CSV)", analytics_csv,
                file_name="analytics_summary.csv", mime="text/csv",
            )

    st.markdown("")

    # Recent predictions table
    history = get_prediction_history(50)
    if len(history) > 0:
        display_cols = ["timestamp", "hour", "day_name", "weather", "location",
                        "predicted_volume", "congestion_level", "traffic_score",
                        "confidence", "model_used"]
        available = [c for c in display_cols if c in history.columns]
        st.dataframe(history[available], use_container_width=True, height=350)
    else:
        st.info("No predictions yet. Use the sidebar to make your first prediction!")

    # Analytics from logs
    if total > 0:
        la1, la2 = st.columns(2)
        with la1:
            st.markdown("#### 🏙️ Location Analytics")
            if len(cong_locs) > 0:
                st.dataframe(cong_locs, use_container_width=True, height=250)
        with la2:
            st.markdown("#### 🌤️ Weather Impact (from logs)")
            w_stats = get_weather_impact_stats()
            if len(w_stats) > 0:
                st.dataframe(w_stats, use_container_width=True, height=250)

    st.markdown("---")
    if st.button("🗑️ Clear Prediction History", type="secondary"):
        clear_history()
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════
#  TAB 7: ABOUT
# ═══════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown('<div class="section-title">ℹ️ About This System</div>', unsafe_allow_html=True)

    st.markdown("""
    ### 🚦 Smart Traffic Prediction System — Ultimate Version

    A machine learning system that predicts traffic congestion levels using historical data,
    weather conditions, and time-based features. Includes trend forecasting, scenario simulation,
    smart travel recommendations, feature impact explanations, email alerts,
    analytics export, and real-time updates.

    ---

    #### 📊 Dataset

    | Property | Detail |
    |----------|--------|
    | **Source** | Synthetically generated using realistic traffic patterns |
    | **Records** | ~26,000+ hourly observations |
    | **Locations** | 10 city zones (Downtown, Highway, Airport, etc.) |
    | **Features** | Hour, Day, Month, Weather, Temperature, Holiday, Location |
    | **Target** | Traffic volume (vehicles per hour) |
    | **Period** | Full calendar year with seasonal variation |

    ---

    #### 🤖 Models Used

    | Model | Type | Use Case |
    |-------|------|----------|
    | **Linear Regression** | Baseline | Simple linear relationship |
    | **Random Forest** | Ensemble (bagging) | Captures non-linear patterns |
    | **Gradient Boosting** | Ensemble (boosting) | Best accuracy, handles complex interactions |
    | **LSTM** | Deep Learning (RNN) | Sequence-based temporal patterns |

    The best-performing model is **automatically selected** based on R² score
    and used for all dashboard predictions.

    ---

    #### 📈 Key Features

    | Feature | Description |
    |---------|-------------|
    | 🔮 **Prediction** | Real-time traffic volume and congestion level |
    | 📊 **Traffic Score** | 0–100 intensity gauge for congestion |
    | 🎯 **Confidence** | Prediction certainty based on model quality + boundary distance |
    | 📋 **Feature Impact** | Shows which inputs drove each prediction |
    | 💡 **Smart Tips** | Best travel times and contextual recommendations |
    | 🔬 **Scenarios** | Compare predictions under different conditions |
    | 🗺️ **Congestion Map** | Interactive Folium map with colored markers |
    | 🔀 **Route Suggestions** | Alternate routes when congestion is high |
    | 📈 **Forecasting** | Trend analysis with moving averages |
    | 📧 **Email Alerts** | Notifications for high congestion |
    | 📋 **History** | SQLite-backed prediction log with export |

    ---

    #### ⚠️ Limitations

    1. **Synthetic Data**: The dataset is generated, not from real traffic sensors.
       Real-world performance would require actual traffic data.
    2. **No Real-Time Feed**: Predictions are based on historical patterns,
       not live traffic streams. The live weather API is optional.
    3. **Fixed Locations**: The 10 city zones are pre-defined.
       Adding new locations requires re-generating data and retraining.
    4. **No Incident Modeling**: Accidents, road closures, and special events
       are not captured by the model.
    5. **Feature Impacts Are Approximate**: The per-prediction feature impact
       uses model importance × feature values, not true SHAP values.
    6. **Single City**: All locations are in one metropolitan area.
       Extending to multiple cities would need separate datasets.

    ---

    #### 🚀 Quick Start

    ```bash
    # 1. Install dependencies
    pip install -r requirements.txt

    # 2. Generate dataset
    python generate_data.py

    # 3. Train models (auto-generates data if needed)
    python train_model.py

    # 4. Run dashboard
    streamlit run app.py
    ```

    ---

    #### 🔑 API Configuration (Optional)

    Create a `.env` file in the project root:

    ```env
    OPENWEATHER_API_KEY=your_key_here
    GOOGLE_MAPS_API_KEY=your_key_here    # optional

    # Email Alerts (optional)
    SMTP_HOST=smtp.gmail.com
    SMTP_PORT=587
    EMAIL_FROM=your_email@gmail.com
    EMAIL_TO=recipient@example.com
    EMAIL_PASSWORD=your_app_password
    ```

    Get a free OpenWeatherMap key at [openweathermap.org](https://openweathermap.org/api)

    ---

    #### 🏗️ Architecture

    | Component | Technology |
    |-----------|------------|
    | Data Processing | Pandas, NumPy |
    | ML Models | scikit-learn (LR, RF, GB), TensorFlow (LSTM) |
    | Visualization | Plotly, Folium |
    | Dashboard | Streamlit |
    | Database | SQLite |
    | Weather API | OpenWeatherMap |
    | Forecasting | Moving Averages, Exponential Smoothing |
    | Alerts | SMTP Email |
    | Export | CSV, Analytics Reports |

    ---

    #### ☁️ Deployment

    **Heroku:**
    ```bash
    heroku create my-traffic-app
    git push heroku main
    ```

    **Render:** Push to GitHub and connect via [render.com](https://render.com)

    **Streamlit Cloud:** Push to GitHub and deploy at [share.streamlit.io](https://share.streamlit.io)

    **Local:** `streamlit run app.py`
    """)


# ───────────────────────────── Footer ──────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:rgba(255,255,255,0.2); padding:8px; font-size:0.8rem;">
    🚦 Smart Traffic Prediction System — Ultimate Version •
    Python • scikit-learn • TensorFlow • Streamlit • Folium • SQLite • Plotly
</div>
""", unsafe_allow_html=True)

# ───────────────────────────── Auto-Refresh ────────────────────────────
if auto_refresh:
    time.sleep(60)
    st.rerun()
