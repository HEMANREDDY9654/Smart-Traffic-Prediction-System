"""
Email Alert System for the Smart Traffic Prediction System — Ultimate Version.
Sends email notifications when high congestion is detected.
Configurable via .env file or environment variables.
"""

import smtplib
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime


def _get_email_config():
    """Load email configuration from environment or .env file."""
    config = {
        "smtp_host": os.environ.get("SMTP_HOST", ""),
        "smtp_port": int(os.environ.get("SMTP_PORT", "587")),
        "email_from": os.environ.get("EMAIL_FROM", ""),
        "email_to": os.environ.get("EMAIL_TO", ""),
        "email_password": os.environ.get("EMAIL_PASSWORD", ""),
    }

    # Try loading from .env if not in environment
    if not config["smtp_host"]:
        env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
        if os.path.exists(env_path):
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if "=" in line and not line.startswith("#"):
                        key, val = line.split("=", 1)
                        key = key.strip().lower()
                        val = val.strip().strip("'\"")
                        if key in config:
                            config[key] = val
                        elif key == "smtp_port":
                            config[key] = int(val)

    return config


def is_email_configured():
    """Check if email alerts are configured."""
    cfg = _get_email_config()
    return bool(cfg["smtp_host"] and cfg["email_from"] and cfg["email_to"] and cfg["email_password"])


def send_congestion_alert(location, congestion_level, volume, weather="N/A",
                          hour="N/A", day="N/A"):
    """
    Send an email alert for high congestion.

    Parameters
    ----------
    location : str — the location with high congestion
    congestion_level : str — "High"
    volume : int — predicted vehicle volume
    weather : str — weather condition
    hour : str — hour of prediction
    day : str — day of prediction

    Returns
    -------
    dict with keys: success (bool), message (str)
    """
    if congestion_level != "High":
        return {"success": False, "message": "Alert only sent for High congestion"}

    cfg = _get_email_config()
    if not is_email_configured():
        print(f"[WARN] Email not configured - High congestion at {location} ({volume:,} vehicles/hr)")
        return {"success": False, "message": "Email not configured. Add SMTP settings to .env"}

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"🚨 High Traffic Alert — {location.replace('_', ' ')}"
        msg["From"] = cfg["email_from"]
        msg["To"] = cfg["email_to"]

        # Plain text version
        text = f"""
HIGH CONGESTION ALERT
=====================
Location:    {location.replace('_', ' ')}
Level:       {congestion_level}
Volume:      {volume:,} vehicles/hr
Weather:     {weather}
Time:        {hour}:00 on {day}
Timestamp:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Consider using an alternate route or delaying your trip.

— Smart Traffic Prediction System
"""

        # HTML version
        html = f"""
<html>
<body style="font-family: 'Inter', Arial, sans-serif; background: #1a1a2e; color: #fff; padding: 20px;">
    <div style="max-width: 500px; margin: 0 auto; background: linear-gradient(135deg, #141428, #1a1a3e);
                border-radius: 16px; padding: 30px; border: 1px solid rgba(255,255,255,0.1);">
        <h2 style="color: #e74c3c; margin-top: 0;">🚨 High Traffic Alert</h2>
        <table style="width: 100%; font-size: 14px; color: #ddd;">
            <tr><td style="padding: 8px 0; color: #888;">📍 Location</td>
                <td style="padding: 8px 0; font-weight: bold;">{location.replace('_', ' ')}</td></tr>
            <tr><td style="padding: 8px 0; color: #888;">🚦 Level</td>
                <td style="padding: 8px 0;">
                    <span style="background: linear-gradient(135deg, #e74c3c, #c0392b);
                                 padding: 4px 14px; border-radius: 20px; color: #fff;
                                 font-weight: 700;">{congestion_level}</span></td></tr>
            <tr><td style="padding: 8px 0; color: #888;">🚗 Volume</td>
                <td style="padding: 8px 0; font-weight: bold; color: #74b9ff;">{volume:,} vehicles/hr</td></tr>
            <tr><td style="padding: 8px 0; color: #888;">🌤️ Weather</td>
                <td style="padding: 8px 0;">{weather}</td></tr>
            <tr><td style="padding: 8px 0; color: #888;">🕐 Time</td>
                <td style="padding: 8px 0;">{hour}:00 on {day}</td></tr>
        </table>
        <div style="margin-top: 20px; padding: 14px; background: rgba(231,76,60,0.15);
                    border: 1px solid rgba(231,76,60,0.3); border-radius: 10px; color: #e74c3c;">
            ⚠️ Consider using an alternate route or delaying your trip.
        </div>
        <p style="color: #555; font-size: 12px; margin-top: 20px;">
            — Smart Traffic Prediction System • {datetime.now().strftime('%Y-%m-%d %H:%M')}
        </p>
    </div>
</body>
</html>
"""

        msg.attach(MIMEText(text, "plain"))
        msg.attach(MIMEText(html, "html"))

        with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"]) as server:
            server.starttls()
            server.login(cfg["email_from"], cfg["email_password"])
            server.sendmail(cfg["email_from"], cfg["email_to"], msg.as_string())

        print(f"[OK] Alert email sent to {cfg['email_to']} for {location}")
        return {"success": True, "message": f"Email sent to {cfg['email_to']}"}

    except Exception as e:
        print(f"[ERROR] Email send failed: {e}")
        return {"success": False, "message": str(e)}


def get_alert_status():
    """Return the current alert system configuration status."""
    configured = is_email_configured()
    cfg = _get_email_config()
    return {
        "configured": configured,
        "smtp_host": cfg["smtp_host"] or "Not set",
        "email_to": cfg["email_to"][:20] + "..." if len(cfg.get("email_to", "")) > 20 else cfg.get("email_to", "Not set"),
    }
