"""
app.py
======
Flask web server — connects the trained ML model to the frontend.

Run:
    python app.py
Then open: http://localhost:5000
"""

import sys
import json
import logging
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import MODEL_FILE, SCALER_FILE, ENCODER_FILE, FEATURES_FILE, META_FILE, STATIC_DIR, TEMPLATES_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

app = Flask(__name__, template_folder=str(TEMPLATES_DIR), static_folder=str(STATIC_DIR))

# ── Load model artifacts once at startup
MODEL    = None
SCALER   = None
ENCODER  = None
FEATURES = None
META     = {}

def load_artifacts():
    global MODEL, SCALER, ENCODER, FEATURES, META
    missing = [f for f in [MODEL_FILE, SCALER_FILE, ENCODER_FILE, FEATURES_FILE]
               if not f.exists()]
    if missing:
        log.error(f"Missing model files: {missing}")
        log.error("Run  python train_model.py  first.")
        return False
    try:
        MODEL    = joblib.load(MODEL_FILE)
        SCALER   = joblib.load(SCALER_FILE)
        ENCODER  = joblib.load(ENCODER_FILE)
        FEATURES = joblib.load(FEATURES_FILE)
        if META_FILE.exists():
            with open(META_FILE) as f:
                META = json.load(f)
        log.info(f"Model loaded: {META.get('best_model','—')}")
        log.info(f"Features: {FEATURES}")
        return True
    except Exception as e:
        log.error(f"Failed to load model: {e}")
        return False


# ── AQI helpers (must match data_loader.py exactly)
def _linear(Cp, lo, hi, Ilo, Ihi):
    if hi == lo: return Ilo
    return round(((Ihi - Ilo) / (hi - lo)) * (Cp - lo) + Ilo)

def _sub(C, bps):
    for lo, hi, ilo, ihi in bps:
        if C <= hi: return _linear(C, lo, hi, ilo, ihi)
    return 500

BP_PM25 = [(0,12,0,50),(12.1,35.4,51,100),(35.5,55.4,101,150),(55.5,150.4,151,200),(150.5,250.4,201,300),(250.5,350.4,301,400),(350.5,500,401,500)]
BP_PM10 = [(0,54,0,50),(55,154,51,100),(155,254,101,150),(255,354,151,200),(355,424,201,300),(425,504,301,400),(505,604,401,500)]
BP_O3   = [(0,54,0,50),(55,70,51,100),(71,85,101,150),(86,105,151,200),(106,200,201,300),(201,404,301,400)]
BP_NO2  = [(0,53,0,50),(54,100,51,100),(101,360,101,150),(361,649,151,200),(650,1249,201,300),(1250,1649,301,400),(1650,2049,401,500)]
BP_SO2  = [(0,35,0,50),(36,75,51,100),(76,185,101,150),(186,304,151,200),(305,604,201,300),(605,804,301,400),(805,1004,401,500)]
BP_CO   = [(0,4.4,0,50),(4.5,9.4,51,100),(9.5,12.4,101,150),(12.5,15.4,151,200),(15.5,30.4,201,300),(30.5,40.4,301,400),(40.5,50.4,401,500)]

AQI_CATEGORIES = [
    (0,50,"Good","#00e676"),
    (51,100,"Moderate","#ffee58"),
    (101,150,"Unhealthy for Sensitive Groups","#ffa726"),
    (151,200,"Unhealthy","#ef5350"),
    (201,300,"Very Unhealthy","#ab47bc"),
    (301,500,"Hazardous","#ff1744"),
]

def get_category(aqi):
    for lo, hi, label, color in AQI_CATEGORIES:
        if aqi <= hi:
            return label, color
    return "Hazardous", "#ff1744"

def get_recommendations(aqi):
    if aqi <= 50:
        return ["✅ Air quality is excellent — enjoy outdoor activities freely.",
                "🪟 Open windows to ventilate your home.",
                "🏃 Ideal for running, cycling, and outdoor sports."]
    if aqi <= 100:
        return ["⚠️ Sensitive individuals should limit prolonged outdoor exertion.",
                "😷 Carry an inhaler if you have asthma.",
                "🪟 Ventilation is generally safe."]
    if aqi <= 150:
        return ["🚸 Sensitive groups (children, elderly, asthmatics) should reduce outdoor time.",
                "😷 Wear N95 masks for extended outdoor exposure.",
                "🏠 Keep windows closed during peak hours (8–10am, 5–8pm).",
                "💧 Drink plenty of water."]
    if aqi <= 200:
        return ["🚫 Avoid all outdoor physical activity.",
                "🏠 Stay indoors, keep windows closed.",
                "😷 Wear N95 respirator if going outside.",
                "🏥 Seek medical help for breathing difficulty."]
    return ["🚨 EMERGENCY LEVEL — Stay indoors, seal windows.",
            "😷 Full respirator required for any outdoor exposure.",
            "🏥 Contact health services if symptoms arise.",
            "📵 Postpone all travel and outdoor activities."]


def build_feature_row(data: dict) -> dict:
    """Convert API input to the feature vector the model expects."""
    import datetime as dt
    now = dt.datetime.now()
    hour        = data.get("hour",        now.hour)
    month       = data.get("month",       now.month)
    day_of_week = data.get("day_of_week", now.weekday())

    pm25 = float(data.get("pm25", 0))
    pm10 = float(data.get("pm10", 0))
    no2  = float(data.get("no2",  0))
    so2  = float(data.get("so2",  0))
    co   = float(data.get("co",   0))
    o3   = float(data.get("o3",   0))
    temp = float(data.get("temperature", 28))
    hum  = float(data.get("humidity",    60))
    wind = float(data.get("wind_speed",  10))
    pres = float(data.get("pressure",    1013))

    # City encoding
    city = str(data.get("city", "unknown"))
    known_cities = list(ENCODER.classes_)
    if city not in known_cities:
        city_enc = 0  # fallback to first class
    else:
        city_enc = int(ENCODER.transform([city])[0])

    row = {
        "pm25": pm25, "pm10": pm10, "no2": no2, "so2": so2, "co": co, "o3": o3,
        "temperature": temp, "humidity": hum, "wind_speed": wind, "pressure": pres,
        "hour_sin":    np.sin(2 * np.pi * hour  / 24),
        "hour_cos":    np.cos(2 * np.pi * hour  / 24),
        "month_sin":   np.sin(2 * np.pi * month / 12),
        "month_cos":   np.cos(2 * np.pi * month / 12),
        "day_of_week": day_of_week,
        "is_weekend":  int(day_of_week >= 5),
        "city_enc":    city_enc,
        "pm25_pm10_ratio": pm25 / max(pm10, 1),
        "no2_so2_sum":     no2 + so2,
        "heat_index":      temp * (hum / 100),
        "wind_humidity":   wind * (1 + hum / 100),
    }
    return row


# ════════════════════════════════════════════════════════════
# Routes
# ════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template("index.html", meta=META)


@app.route("/api/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify({"error": "Model not loaded. Run train_model.py first."}), 503

    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "No JSON data received"}), 400

        # Validate required fields
        required = ["pm25", "pm10"]
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({"error": f"Missing required fields: {missing}"}), 400

        # Build feature row
        row = build_feature_row(data)

        # Only use features the model was trained on
        feature_values = [row.get(f, 0) for f in FEATURES]
        X = pd.DataFrame([feature_values], columns=FEATURES)

        # Predict
        raw_pred = float(MODEL.predict(X)[0])
        aqi = max(0, min(500, round(raw_pred)))

        category, color = get_category(aqi)
        recommendations = get_recommendations(aqi)

        # Also compute formula-based AQI for comparison
        formula_aqi = compute_formula_aqi(
            float(data.get("pm25", 0)),
            float(data.get("pm10", 0)),
            float(data.get("no2",  0)),
            float(data.get("so2",  0)),
            float(data.get("co",   0)),
            float(data.get("o3",   0)),
        )

        return jsonify({
            "aqi":             aqi,
            "formula_aqi":     formula_aqi,
            "category":        category,
            "color":           color,
            "recommendations": recommendations,
            "model_used":      META.get("best_model", "ML Model"),
            "confidence":      round(META.get("cv_r2_mean", 0.95) * 100, 1),
        })

    except ValueError as e:
        return jsonify({"error": f"Invalid value: {str(e)}"}), 400
    except Exception as e:
        log.error(f"Prediction error: {e}", exc_info=True)
        return jsonify({"error": "Prediction failed. Check server logs."}), 500


def compute_formula_aqi(pm25, pm10, no2, so2, co, o3):
    """Direct EPA formula AQI (no ML) — used as sanity check on frontend."""
    try:
        o3_ppb  = o3  / 1.96
        no2_ppb = no2 / 1.88
        so2_ppb = so2 / 2.62
        co_ppm  = co  / 1145
        return max([
            _sub(min(pm25,  500), BP_PM25),
            _sub(min(pm10,  604), BP_PM10),
            _sub(min(o3_ppb,404), BP_O3),
            _sub(min(no2_ppb,2049), BP_NO2),
            _sub(min(so2_ppb,1004), BP_SO2),
            _sub(min(co_ppm, 50),   BP_CO),
        ])
    except Exception:
        return 0


@app.route("/api/model-info")
def model_info():
    """Return model metadata for display on frontend."""
    return jsonify(META)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL is not None})


if __name__ == "__main__":
    ok = load_artifacts()
    if not ok:
        print("\n⚠️  Model not loaded — run  python train_model.py  first.")
        print("   Starting server anyway (predict endpoint will return 503)\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
