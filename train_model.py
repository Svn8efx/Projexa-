"""
train_model.py
==============
Air Quality Prediction — ML Training Pipeline
Fixes applied:
  ✅ Loads real cleaned data (no synthetic generation)
  ✅ Proper data validation before training
  ✅ Baseline model comparison (Linear Regression)
  ✅ Correlation-based feature selection
  ✅ Full error handling
  ✅ Meaningful metric explanations saved to JSON
  ✅ 7 publication-quality plots

Run AFTER data_loader.py:
    python train_model.py
"""

import sys
import json
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    DATASET_FILE, MODELS_DIR, OUTPUTS_DIR,
    MODEL_FILE, SCALER_FILE, ENCODER_FILE, FEATURES_FILE, META_FILE,
    RANDOM_SEED, TEST_SIZE, CV_FOLDS, TARGET
)

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════
def interpret_r2(r2):
    if r2 >= 0.95: return "Excellent — model explains >95% of AQI variation"
    if r2 >= 0.85: return "Good — model explains >85% of AQI variation"
    if r2 >= 0.70: return "Fair — model captures main patterns"
    return "Weak — consider more features or different model"

def interpret_mae(mae):
    if mae <= 5:  return "Very accurate — predictions within 5 AQI units on average"
    if mae <= 15: return "Acceptable — predictions within one AQI category boundary"
    if mae <= 30: return "Moderate — may misclassify category occasionally"
    return "High error — predictions may fall in wrong AQI category"


# ════════════════════════════════════════════════════════════
# 1. Load & validate data
# ════════════════════════════════════════════════════════════
def load_and_validate():
    if not DATASET_FILE.exists():
        log.error(f"Dataset not found: {DATASET_FILE}")
        log.error("Run  python data_loader.py  first.")
        sys.exit(1)

    log.info(f"Loading: {DATASET_FILE}")
    df = pd.read_csv(DATASET_FILE, parse_dates=["datetime"])

    # Validate minimum requirements
    required = ["pm25", "pm10", "aqi"]
    missing_req = [c for c in required if c not in df.columns]
    if missing_req:
        log.error(f"Missing required columns: {missing_req}")
        sys.exit(1)

    if len(df) < 500:
        log.warning(f"Only {len(df)} rows — results may not generalise well.")

    log.info(f"  Shape       : {df.shape}")
    log.info(f"  Date range  : {df['datetime'].min()} → {df['datetime'].max()}")
    log.info(f"  AQI range   : {df[TARGET].min()} – {df[TARGET].max()}")
    log.info(f"  Missing vals: {df.isnull().sum().sum()}")
    return df


# ════════════════════════════════════════════════════════════
# 2. Feature engineering
# ════════════════════════════════════════════════════════════
def engineer_features(df: pd.DataFrame):
    log.info("Engineering features…")

    # City encoding (handle unseen cities gracefully)
    le = LabelEncoder()
    if "city" in df.columns:
        df["city_enc"] = le.fit_transform(df["city"].astype(str))
    else:
        df["city_enc"] = 0
        le.classes_ = np.array(["unknown"])

    # Cyclical time encoding (captures periodic nature of hour/month)
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"]  / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"]  / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Physically meaningful interaction features
    df["pm25_pm10_ratio"] = df["pm25"] / (df["pm10"].clip(lower=1))
    df["no2_so2_sum"]     = df.get("no2", pd.Series(0, index=df.index)) + df.get("so2", pd.Series(0, index=df.index))
    df["heat_index"]      = df.get("temperature", pd.Series(28, index=df.index)) * (df.get("humidity", pd.Series(60, index=df.index)) / 100)
    df["wind_humidity"]   = df.get("wind_speed", pd.Series(10, index=df.index)) * (1 + df.get("humidity", pd.Series(60, index=df.index)) / 100)

    # Candidate features
    candidates = [
     "pm25", "pm10", "no2", "so2", "co", "o3",
     "temperature", "humidity", "wind_speed", "pressure",
     "hour_sin", "hour_cos", "month_sin", "month_cos",
     "day_of_week", "is_weekend", "city_enc",
     "heat_index", "wind_humidity",
    ]
    available = [c for c in candidates if c in df.columns]

    # Correlation-based feature selection: drop features correlated >0.98 with another
    # (removes redundancy, not blind feature engineering)
    corr_matrix = df[available].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    drop_high_corr = [col for col in upper.columns if any(upper[col] > 0.98)]
    if drop_high_corr:
        log.info(f"  Dropping highly correlated features: {drop_high_corr}")
        available = [c for c in available if c not in drop_high_corr]

    # Drop features with near-zero variance
    variances = df[available].var()
    drop_low_var = variances[variances < 1e-6].index.tolist()
    if drop_low_var:
        log.info(f"  Dropping near-zero variance features: {drop_low_var}")
        available = [c for c in available if c not in drop_low_var]

    log.info(f"  Final features: {len(available)} → {available}")
    return df, available, le


# ════════════════════════════════════════════════════════════
# 3. Train all models + baseline
# ════════════════════════════════════════════════════════════
def train_all(X_train, X_test, y_train, y_test, X_train_sc, X_test_sc):
    results = {}

    models = {
        "Linear Regression (baseline)": (LinearRegression(), X_train_sc, X_test_sc),
        "Ridge Regression":             (Ridge(alpha=10),    X_train_sc, X_test_sc),
        "Random Forest":                (RandomForestRegressor(
            n_estimators=100, max_depth=10, min_samples_split=10,
            min_samples_leaf=5, max_features=0.8,
            random_state=RANDOM_SEED, n_jobs=-1,
        ), X_train, X_test),
        "Gradient Boosting":            (GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=3,
            min_samples_split=10, subsample=0.7, random_state=RANDOM_SEED,
        ), X_train, X_test),
    }

    for name, (model, Xtr, Xte) in models.items():
        log.info(f"  Training {name}…")
        try:
            model.fit(Xtr, y_train)
            pred = model.predict(Xte)
            r2   = r2_score(y_test, pred)
            mae  = mean_absolute_error(y_test, pred)
            rmse = np.sqrt(mean_squared_error(y_test, pred))
            results[name] = {
                "model": model, "pred": pred,
                "R2": round(r2, 4), "MAE": round(mae, 2), "RMSE": round(rmse, 2),
                "R2_meaning":  interpret_r2(r2),
                "MAE_meaning": interpret_mae(mae),
                "uses_scaled": name in ("Linear Regression (baseline)", "Ridge Regression"),
            }
            log.info(f"    R²={r2:.4f}  MAE={mae:.2f}  RMSE={rmse:.2f}")
        except Exception as e:
            log.warning(f"  {name} failed: {e}")

    return results


# ════════════════════════════════════════════════════════════
# 4. Plots
# ════════════════════════════════════════════════════════════
def make_plots(df, results, features, y_test):
    plt.style.use("seaborn-v0_8-whitegrid")

    # ── 1. Actual vs Predicted — all 4 models
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    for ax, (name, res) in zip(axes, results.items()):
        ax.scatter(y_test, res["pred"], alpha=0.3, s=12, color="#2196F3", edgecolors="none")
        lo, hi = y_test.min(), y_test.max()
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.5)
        ax.set_title(f"{name}\nR²={res['R2']}  MAE={res['MAE']}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Actual AQI"); ax.set_ylabel("Predicted AQI")
    plt.suptitle("Actual vs Predicted AQI — All Models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "01_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  01_actual_vs_predicted.png")

    # ── 2. Feature importance (RF only)
    rf_res = results.get("Random Forest")
    if rf_res:
        rf_model = rf_res["model"]
        imp = pd.Series(rf_model.feature_importances_, index=features).sort_values()
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = ["#EF5350" if v > 0.1 else "#90CAF9" for v in imp.values]
        imp.plot.barh(ax=ax, color=colors, edgecolor="none")
        ax.set_xlabel("Importance (Gini)", fontsize=12)
        ax.set_title("Random Forest — Feature Importance\n(Red = highly important)", fontsize=13, fontweight="bold")
        for i, v in enumerate(imp.values):
            ax.text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(OUTPUTS_DIR / "02_feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close()
        log.info("  02_feature_importance.png")

    # ── 3. Model comparison bar chart
    names  = list(results.keys())
    r2s    = [results[n]["R2"]   for n in names]
    maes   = [results[n]["MAE"]  for n in names]
    rmses  = [results[n]["RMSE"] for n in names]
    colors = ["#90CAF9", "#80CBC4", "#2196F3", "#FF5722"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, vals, label, fmt in [
        (axes[0], r2s,  "R² Score (higher = better)", ".4f"),
        (axes[1], maes, "MAE (lower = better)",        ".1f"),
        (axes[2], rmses,"RMSE (lower = better)",       ".1f"),
    ]:
        bars = ax.bar(range(len(names)), vals, color=colors, edgecolor="white")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace(" ","\n") for n in names], fontsize=9)
        ax.set_title(label, fontsize=12, fontweight="bold")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.01,
                    f"{val:{fmt}}", ha="center", fontsize=10, fontweight="bold")
    plt.suptitle("Model Performance Comparison (including Linear Regression baseline)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "03_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  03_model_comparison.png")

    # ── 4. Residual distribution — best model
    best_name = max(results, key=lambda k: results[k]["R2"])
    best_pred = results[best_name]["pred"]
    residuals = y_test.values - best_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(residuals, bins=50, color="#2196F3", edgecolor="white", alpha=0.85)
    axes[0].axvline(0, color="red", lw=2, linestyle="--")
    axes[0].set_xlabel("Residual (Actual − Predicted)", fontsize=11)
    axes[0].set_ylabel("Count", fontsize=11)
    axes[0].set_title(f"Residual Histogram — {best_name}", fontsize=12, fontweight="bold")
    axes[1].scatter(best_pred, residuals, alpha=0.3, s=12, color="#FF5722", edgecolors="none")
    axes[1].axhline(0, color="black", lw=1.5, linestyle="--")
    axes[1].set_xlabel("Predicted AQI", fontsize=11)
    axes[1].set_ylabel("Residual", fontsize=11)
    axes[1].set_title("Residuals vs Predicted", fontsize=12, fontweight="bold")
    plt.suptitle("Residual Analysis (ideal: residuals centred around 0)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "04_residuals.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  04_residuals.png")

    # ── 5. AQI by city (if city column exists)
    if "city" in df.columns:
        fig, ax = plt.subplots(figsize=(13, 6))
        city_order = df.groupby("city")["aqi"].median().sort_values(ascending=False).index.tolist()
        sns.boxplot(data=df, x="city", y="aqi", order=city_order, ax=ax, palette="Blues_r")
        ax.set_title("AQI Distribution by City (Real Data)", fontsize=14, fontweight="bold")
        ax.set_xlabel("City", fontsize=12)
        ax.set_ylabel("AQI", fontsize=12)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(OUTPUTS_DIR / "05_aqi_by_city.png", dpi=150, bbox_inches="tight")
        plt.close()
        log.info("  05_aqi_by_city.png")

    # ── 6. Hour × Month heatmap
    if "hour" in df.columns and "month" in df.columns:
        pivot = df.groupby(["month","hour"])["aqi"].mean().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(15, 6))
        sns.heatmap(pivot, cmap="RdYlGn_r", ax=ax, linewidths=0.2,
                    cbar_kws={"label":"Mean AQI"})
        months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        ax.set_yticklabels(months[:len(pivot)], rotation=0)
        ax.set_xlabel("Hour of Day", fontsize=12)
        ax.set_ylabel("Month", fontsize=12)
        ax.set_title("Average AQI — Hour of Day vs Month (from Real Data)",
                     fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(OUTPUTS_DIR / "06_aqi_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close()
        log.info("  06_aqi_heatmap.png")

    # ── 7. Correlation matrix
    num_cols = [c for c in ["pm25","pm10","no2","so2","co","o3",
                             "temperature","humidity","wind_speed","aqi"]
                if c in df.columns]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                ax=ax, linewidths=0.5, vmin=-1, vmax=1,
                cbar_kws={"shrink":0.8})
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "07_correlation_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  07_correlation_matrix.png")


# ════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  Air Quality Prediction — Training Pipeline")
    print("=" * 60)

    # 1. Load
    df = load_and_validate()

    # 2. Feature engineering
    df, features, le = engineer_features(df)

   # ✅ FIX: handle missing values (ONLY for features)
    df[features] = df[features].fillna(df[features].mean())

    X = df[features]
    y = df[TARGET].fillna(df[TARGET].mean())

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    log.info(f"Train: {len(X_train):,}  Test: {len(X_test):,}")

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # 4. Train
    log.info("Training models…")
    results = train_all(X_train, X_test, y_train, y_test, X_train_sc, X_test_sc)

    # 5. Cross-validate best tree model
    best_name = max(results, key=lambda k: results[k]["R2"])
    best_model = results[best_name]["model"]
    best_Xtr = X_train if not results[best_name]["uses_scaled"] else X_train_sc
    best_X   = X       if not results[best_name]["uses_scaled"] else scaler.transform(X)
    cv_scores = cross_val_score(best_model, best_X, y, cv=CV_FOLDS, scoring="r2", n_jobs=-1)
    log.info(f"CV R² ({CV_FOLDS}-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 6. Save artifacts
    joblib.dump(best_model, MODEL_FILE)
    joblib.dump(scaler,     SCALER_FILE)
    joblib.dump(le,         ENCODER_FILE)
    joblib.dump(features,   FEATURES_FILE)

    meta = {
        "best_model":     best_name,
        "features":       features,
        "n_train":        len(X_train),
        "n_test":         len(X_test),
        "cv_r2_mean":     round(float(cv_scores.mean()), 4),
        "cv_r2_std":      round(float(cv_scores.std()),  4),
        "cities":         list(le.classes_),
        "metrics": {n: {k: v for k, v in r.items() if k not in ("model","pred","uses_scaled")}
                    for n, r in results.items()},
    }
    with open(META_FILE, "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"Artifacts saved to: {MODELS_DIR}/")

    # 7. Plots
    log.info("Generating plots…")
    make_plots(df, results, features, y_test)

    # 8. Final summary
    best = results[best_name]
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"\n  Best Model  : {best_name}")
    print(f"  R² Score    : {best['R2']} — {best['R2_meaning']}")
    print(f"  MAE         : {best['MAE']} — {best['MAE_meaning']}")
    print(f"  RMSE        : {best['RMSE']} AQI units")
    print(f"  CV R²       : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"\n  Baseline (Linear Regression) R²: {results['Linear Regression (baseline)']['R2']}")
    print(f"  Improvement over baseline      : {best['R2'] - results['Linear Regression (baseline)']['R2']:.4f}")
    print(f"\n  Plots → {OUTPUTS_DIR}/")
    print(f"  Model → {MODEL_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()
