"""
data_loader.py
==============
Loads and cleans the real Indian air quality dataset from Kaggle
(rohanrao/air-quality-data-in-india) OR any CPCB CSV download.

HOW TO GET THE REAL DATASET
────────────────────────────
Option A — Kaggle (Recommended):
  1. Go to: https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india
  2. Click "Download" (free account required)
  3. Unzip → you get "city_day.csv" and "city_hour.csv"
  4. Place BOTH files inside:  data/raw/

Option B — CPCB Official:
  1. Go to: https://cpcb.nic.in/automatic-monitoring-data/
  2. Select city + date range + download CSV
  3. Place CSV files inside:  data/raw/

Option C — data.gov.in:
  1. Go to: https://data.gov.in/search?title=air+quality
  2. Download any air quality dataset CSV
  3. Place inside: data/raw/

Run this file once:
    python data_loader.py
It produces: data/processed/air_quality_clean.csv
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_RAW, DATA_PROCESSED, DATASET_FILE

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ── US EPA AQI sub-index calculation (same as website)
def _linear(Cp, lo, hi, Ilo, Ihi):
    if hi == lo:
        return Ilo
    return round(((Ihi - Ilo) / (hi - lo)) * (Cp - lo) + Ilo)

def _sub(C, bps):
    for lo, hi, ilo, ihi in bps:
        if C <= hi:
            return _linear(C, lo, hi, ilo, ihi)
    return 500

BP_PM25 = [(0,12,0,50),(12.1,35.4,51,100),(35.5,55.4,101,150),(55.5,150.4,151,200),(150.5,250.4,201,300),(250.5,350.4,301,400),(350.5,500,401,500)]
BP_PM10 = [(0,54,0,50),(55,154,51,100),(155,254,101,150),(255,354,151,200),(355,424,201,300),(425,504,301,400),(505,604,401,500)]
BP_O3   = [(0,54,0,50),(55,70,51,100),(71,85,101,150),(86,105,151,200),(106,200,201,300),(201,404,301,400)]
BP_NO2  = [(0,53,0,50),(54,100,51,100),(101,360,101,150),(361,649,151,200),(650,1249,201,300),(1250,1649,301,400),(1650,2049,401,500)]
BP_SO2  = [(0,35,0,50),(36,75,51,100),(76,185,101,150),(186,304,151,200),(305,604,201,300),(605,804,301,400),(805,1004,401,500)]
BP_CO   = [(0,4.4,0,50),(4.5,9.4,51,100),(9.5,12.4,101,150),(12.5,15.4,151,200),(15.5,30.4,201,300),(30.5,40.4,301,400),(40.5,50.4,401,500)]

def compute_aqi_row(pm25, pm10, no2_ugm3, so2_ugm3, co_ugm3, o3_ugm3):
    """Compute US EPA AQI from μg/m³ values (as returned by sensors/APIs)."""
    try:
        o3_ppb  = float(o3_ugm3)  / 1.96
        no2_ppb = float(no2_ugm3) / 1.88
        so2_ppb = float(so2_ugm3) / 2.62
        co_ppm  = float(co_ugm3)  / 1145
        indices = [
            _sub(min(float(pm25), 500),    BP_PM25),
            _sub(min(float(pm10), 604),    BP_PM10),
            _sub(min(o3_ppb,  404),        BP_O3),
            _sub(min(no2_ppb, 2049),       BP_NO2),
            _sub(min(so2_ppb, 1004),       BP_SO2),
            _sub(min(co_ppm,  50),         BP_CO),
        ]
        return max(indices)
    except Exception:
        return np.nan

def aqi_category(aqi):
    if pd.isna(aqi):    return "Unknown"
    if aqi <= 50:        return "Good"
    if aqi <= 100:       return "Moderate"
    if aqi <= 150:       return "Unhealthy for Sensitive Groups"
    if aqi <= 200:       return "Unhealthy"
    if aqi <= 300:       return "Very Unhealthy"
    return               "Hazardous"


# ════════════════════════════════════════════════════════════
# Loader A — Kaggle "city_day.csv"  (primary target)
# ════════════════════════════════════════════════════════════
def load_kaggle_city_day(path: Path) -> pd.DataFrame:
    log.info(f"Loading Kaggle city_day: {path}")
    df = pd.read_csv(path, parse_dates=["Date"])

    # Standardise column names to lowercase
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    rename = {
        "date":   "datetime",
        "city":   "city",
        "pm2.5":  "pm25",
        "pm10":   "pm10",
        "no2":    "no2",
        "so2":    "so2",
        "co":     "co",
        "o3":     "o3",
        "aqi":    "aqi_original",   # keep original for comparison
    }
    # Only rename columns that exist
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # Add placeholder weather cols (Kaggle daily data doesn't include weather)
    # These will be NaN → filled with city-level medians during cleaning
    for col in ["temperature", "humidity", "wind_speed", "pressure"]:
        if col not in df.columns:
            df[col] = np.nan

    return df


# ════════════════════════════════════════════════════════════
# Loader B — Kaggle "city_hour.csv"
# ════════════════════════════════════════════════════════════
def load_kaggle_city_hour(path: Path) -> pd.DataFrame:
    log.info(f"Loading Kaggle city_hour: {path}")
    df = pd.read_csv(path, parse_dates=["Datetime"])
    df.columns = [c.strip().lower().replace(" ", "_").replace(".", "") for c in df.columns]
    rename = {"datetime": "datetime", "city": "city",
              "pm25":  "pm25", "pm10": "pm10", "no2": "no2",
              "so2":   "so2",  "co":   "co",   "o3":  "o3"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    for col in ["temperature", "humidity", "wind_speed", "pressure"]:
        if col not in df.columns:
            df[col] = np.nan
    return df


# ════════════════════════════════════════════════════════════
# Loader C — Generic CPCB / data.gov.in CSV
# ════════════════════════════════════════════════════════════
def load_generic_cpcb(path: Path) -> pd.DataFrame:
    log.info(f"Loading generic CSV: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_").replace(".", "") for c in df.columns]

    # Common CPCB column aliases
    aliases = {
        "station": "city", "location": "city", "place": "city",
        "date":    "datetime", "timestamp": "datetime",
        "pm2_5":  "pm25", "pm2.5": "pm25", "pm_25": "pm25",
        "pm_10":  "pm10",
        "no_2":   "no2",
        "so_2":   "so2",
        "temp":   "temperature", "temp_c": "temperature",
        "rh":     "humidity", "relative_humidity": "humidity",
        "ws":     "wind_speed", "wind": "wind_speed",
    }
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns})

    for col in ["temperature", "humidity", "wind_speed", "pressure"]:
        if col not in df.columns:
            df[col] = np.nan

    if "datetime" not in df.columns:
        raise ValueError("Cannot find a date/time column. Check your CSV headers.")

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    return df


# ════════════════════════════════════════════════════════════
# Main cleaning pipeline
# ════════════════════════════════════════════════════════════
def clean(df: pd.DataFrame) -> pd.DataFrame:
    log.info(f"Raw shape: {df.shape}")
    initial = len(df)

    # ── 1. Parse datetime
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"])
    log.info(f"  After datetime parse: {len(df)} rows")

    # ── 2. Must have at least pm25 OR pm10
    df = df.dropna(subset=["pm25", "pm10"], how="all")
    log.info(f"  After requiring pm25/pm10: {len(df)} rows")

    # ── 3. Clip physical outliers (sensor faults)
    LIMITS = {
        "pm25": (0, 900), "pm10": (0, 1200),
        "no2":  (0, 500), "so2":  (0, 1000),
        "co":   (0, 50000), "o3":  (0, 500),
        "temperature": (-20, 55), "humidity": (0, 100),
        "wind_speed":  (0, 120),  "pressure": (900, 1100),
    }
    for col, (lo, hi) in LIMITS.items():
        if col in df.columns:
            before = df[col].isna().sum()
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
            flagged = df[col].isna().sum() - before
            if flagged:
                log.info(f"  Outlier-nulled {flagged} values in '{col}'")

    # ── 4. Fill missing pollutants with city-level median (same month)
    #       This is the correct approach — not global mean
    pollutants = ["pm25", "pm10", "no2", "so2", "co", "o3"]
    df["month"] = df["datetime"].dt.month
    if "city" in df.columns:
        for col in pollutants:
            if col in df.columns:
                df[col] = df.groupby(["city", "month"])[col].transform(
                    lambda x: x.fillna(x.median())
                )
        # Fallback: city-level median
        for col in pollutants:
            if col in df.columns:
                df[col] = df.groupby("city")[col].transform(
                    lambda x: x.fillna(x.median())
                )

    # ── 5. Fill weather with city median
    weather_cols = ["temperature", "humidity", "wind_speed", "pressure"]
    if "city" in df.columns:
        for col in weather_cols:
            if col in df.columns:
                df[col] = df.groupby("city")[col].transform(
                    lambda x: x.fillna(x.median())
                )
    # Global fallback
    weather_defaults = {"temperature": 28, "humidity": 60, "wind_speed": 10, "pressure": 1013}
    for col, default in weather_defaults.items():
        if col in df.columns:
            df[col] = df[col].fillna(default)

    # ── 6. Drop rows still missing core pollutants after imputation
    df = df.dropna(subset=["pm25", "pm10"])
    log.info(f"  After imputation + final drop: {len(df)} rows")

    # ── 7. Recalculate AQI from pollutants (consistent with website formula)
    df["aqi"] = df.apply(lambda r: compute_aqi_row(
        r.get("pm25", 0), r.get("pm10", 0),
        r.get("no2",  0), r.get("so2",  0),
        r.get("co",   0), r.get("o3",   0),
    ), axis=1)
    df = df.dropna(subset=["aqi"])
    df["aqi"] = df["aqi"].astype(int)

    # ── 8. Time features
    df["hour"]        = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["month"]       = df["datetime"].dt.month
    df["year"]        = df["datetime"].dt.year
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)
    df["season"]      = df["month"].map({
        12:"winter",1:"winter",2:"winter",
        3:"summer",4:"summer",5:"summer",
        6:"monsoon",7:"monsoon",8:"monsoon",9:"monsoon",
        10:"post_monsoon",11:"post_monsoon"
    })

    # ── 9. Category label
    df["aqi_category"] = df["aqi"].apply(aqi_category)

    # ── 10. Keep only useful columns, sorted by time
    keep = ["datetime","city","pm25","pm10","no2","so2","co","o3",
            "temperature","humidity","wind_speed","pressure",
            "hour","day_of_week","month","year","is_weekend","season",
            "aqi","aqi_category"]
    keep = [c for c in keep if c in df.columns]
    df = df[keep].sort_values("datetime").reset_index(drop=True)

    removed = initial - len(df)
    log.info(f"  Removed {removed} rows ({removed/initial*100:.1f}%)")
    log.info(f"  Final shape: {df.shape}")
    return df


# ════════════════════════════════════════════════════════════
# Entry point
# ════════════════════════════════════════════════════════════
def run():
    raw_files = list(DATA_RAW.glob("*.csv"))
    if not raw_files:
        print("\n" + "="*60)
        print("  NO DATA FILES FOUND in data/raw/")
        print("="*60)
        print("""
  HOW TO GET THE REAL DATASET:
  ─────────────────────────────
  Step 1: Go to this Kaggle page (free account required):
          https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

  Step 2: Click the "Download" button → downloads a .zip file

  Step 3: Unzip it — you'll get:
            city_day.csv   ← daily averages per city
            city_hour.csv  ← hourly readings per city

  Step 4: Copy BOTH files into:
            {path}

  Step 5: Run this script again:
            python data_loader.py

  Alternative — CPCB official data:
    https://cpcb.nic.in/automatic-monitoring-data/

  Alternative — data.gov.in:
    https://data.gov.in/search?title=air+quality
""".format(path=DATA_RAW))
        return False

    log.info(f"Found {len(raw_files)} file(s) in data/raw/")
    dfs = []
    for f in raw_files:
        try:
            name = f.name.lower()
            if "city_hour" in name:
                dfs.append(load_kaggle_city_hour(f))
            elif "city_day" in name:
                dfs.append(load_kaggle_city_day(f))
            else:
                dfs.append(load_generic_cpcb(f))
        except Exception as e:
            log.warning(f"  Skipped {f.name}: {e}")

    if not dfs:
        log.error("No files could be loaded.")
        return False

    combined = pd.concat(dfs, ignore_index=True)
    log.info(f"Combined raw: {combined.shape}")

    cleaned = clean(combined)

    DATASET_FILE.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(DATASET_FILE, index=False)
    log.info(f"\n✅ Saved: {DATASET_FILE}")

    print("\n" + "="*55)
    print("  DATA LOADING COMPLETE")
    print("="*55)
    print(f"  Total records  : {len(cleaned):,}")
    print(f"  Date range     : {cleaned['datetime'].min().date()} → {cleaned['datetime'].max().date()}")
    if "city" in cleaned.columns:
        print(f"  Cities         : {cleaned['city'].nunique()} — {sorted(cleaned['city'].unique())}")
    print(f"  AQI range      : {cleaned['aqi'].min()} – {cleaned['aqi'].max()}")
    print(f"  Missing values : {cleaned.isnull().sum().sum()}")
    print(f"\n  Category breakdown:")
    for cat, count in cleaned["aqi_category"].value_counts().items():
        pct = count / len(cleaned) * 100
        print(f"    {cat:<35} {count:>6,}  ({pct:.1f}%)")
    print("="*55)
    return True


if __name__ == "__main__":
    run()
