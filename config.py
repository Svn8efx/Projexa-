"""
config.py — Central configuration for the entire project.
Change paths here; nothing else needs editing.
"""
from pathlib import Path

# ── Root of the project (wherever this file lives)
ROOT = Path(__file__).resolve().parent

# ── Data
DATA_RAW       = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATASET_FILE   = DATA_PROCESSED / "air_quality_clean.csv"

# ── Models
MODELS_DIR     = ROOT / "models"
MODEL_FILE     = MODELS_DIR / "best_model.pkl"
SCALER_FILE    = MODELS_DIR / "scaler.pkl"
ENCODER_FILE   = MODELS_DIR / "label_encoder.pkl"
FEATURES_FILE  = MODELS_DIR / "feature_names.pkl"
META_FILE      = MODELS_DIR / "model_meta.json"

# ── Outputs (plots, reports)
OUTPUTS_DIR    = ROOT / "outputs"

# ── Web app
TEMPLATES_DIR  = ROOT / "templates"
STATIC_DIR     = ROOT / "static"

# ── ML settings
RANDOM_SEED    = 42
TEST_SIZE      = 0.20
CV_FOLDS       = 5

# ── Target column and feature groups
TARGET         = "aqi"

POLLUTANT_COLS = ["pm25", "pm10", "no2", "so2", "co", "o3"]
WEATHER_COLS   = ["temperature", "humidity", "wind_speed", "pressure"]
TIME_COLS      = ["hour", "day_of_week", "month", "is_weekend"]

# AQI categories (US EPA)
AQI_CATEGORIES = [
    (0,   50,  "Good",                          "#00e676"),
    (51,  100, "Moderate",                       "#ffee58"),
    (101, 150, "Unhealthy for Sensitive Groups", "#ffa726"),
    (151, 200, "Unhealthy",                      "#ef5350"),
    (201, 300, "Very Unhealthy",                 "#ab47bc"),
    (301, 500, "Hazardous",                      "#ff1744"),
]

# Create all dirs on import
for d in [DATA_RAW, DATA_PROCESSED, MODELS_DIR, OUTPUTS_DIR, TEMPLATES_DIR, STATIC_DIR]:
    d.mkdir(parents=True, exist_ok=True)
