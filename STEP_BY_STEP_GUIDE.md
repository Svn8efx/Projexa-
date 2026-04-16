# How to Run AirSense — Step by Step

---

## PROJECT STRUCTURE

```
air_quality_project/
│
├── config.py                ← Central config (all paths in one place)
├── data_loader.py           ← Loads & cleans real Kaggle/CPCB data
├── train_model.py           ← Trains ML models, saves artifacts, makes plots
├── app.py                   ← Flask web server (connects ML to frontend)
├── requirements.txt         ← Python dependencies
│
├── data/
│   ├── raw/                 ← PUT YOUR DOWNLOADED CSV FILES HERE
│   └── processed/
│       └── air_quality_clean.csv   ← Auto-generated after step 3
│
├── models/                  ← Auto-generated after step 4
│   ├── best_model.pkl
│   ├── random_forest.pkl
│   ├── gradient_boosting.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   ├── feature_names.pkl
│   └── model_meta.json
│
├── outputs/                 ← 7 plots auto-generated after step 4
│   ├── 01_actual_vs_predicted.png
│   ├── 02_feature_importance.png
│   ├── 03_model_comparison.png
│   ├── 04_residuals.png
│   ├── 05_aqi_by_city.png
│   ├── 06_aqi_heatmap.png
│   └── 07_correlation_matrix.png
│
├── templates/
│   └── index.html           ← Main webpage (served by Flask)
│
└── static/
    ├── css/
    │   └── style.css        ← All styles
    └── js/
        └── app.js           ← Frontend JavaScript
```

---

## FILE PURPOSES — EVERY FILE EXPLAINED

| File | What it does | When it runs |
|---|---|---|
| `config.py` | Stores all file paths and settings in one place. No other file uses hardcoded paths. | Imported by every other file |
| `data_loader.py` | Downloads/reads real Kaggle or CPCB data, cleans it, removes outliers, fills missing values, recalculates AQI consistently | Once, before training |
| `train_model.py` | Trains 4 models (Linear baseline, Ridge, Random Forest, Gradient Boosting), evaluates all, picks best, saves to `models/`, generates 7 plots | Once (or whenever you retrain) |
| `app.py` | Flask web server. Loads the trained model and serves the website. Provides `/api/predict` which the browser calls to get ML predictions | Every time you run the site |
| `templates/index.html` | The main webpage HTML. Uses Jinja2 template tags to receive data from Flask | Served by Flask |
| `static/css/style.css` | All visual styling for the website | Loaded by browser |
| `static/js/app.js` | Frontend JavaScript — fetches live air quality from Open-Meteo, calls `/api/predict` on the Flask server, displays results | Runs in browser |
| `requirements.txt` | Lists all Python packages needed | `pip install -r requirements.txt` |

---

## STEP 1 — Install Python dependencies

```bash
pip install -r requirements.txt
```

Required packages: pandas, numpy, scikit-learn, matplotlib, seaborn, joblib, flask

---

## STEP 2 — Get the real dataset (Kaggle)

**Option A — Kaggle (Best — real CPCB data 2015-2020)**

1. Go to: https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india
2. Create a free Kaggle account if you don't have one
3. Click the **Download** button
4. Unzip the downloaded file — you get these files:
   - `city_day.csv`   ← daily city-level averages
   - `city_hour.csv`  ← hourly readings
5. Copy both files into the `data/raw/` folder of this project

**Option B — CPCB Official**

1. Go to: https://cpcb.nic.in/automatic-monitoring-data/
2. Select State → City → Station → Date range
3. Click Download → CSV
4. Place CSV in `data/raw/`

**Option C — data.gov.in**

1. Go to: https://data.gov.in/search?title=air+quality
2. Download any air quality CSV
3. Place in `data/raw/`

---

## STEP 3 — Load and clean the data

```bash
python data_loader.py
```

This will:
- Read your CSV from `data/raw/`
- Remove sensor faults and outliers
- Fill missing values with city-level medians
- Recalculate AQI using US EPA formula
- Save clean data to `data/processed/air_quality_clean.csv`
- Print a summary of the dataset

---

## STEP 4 — Train the ML model

```bash
python train_model.py
```

This will:
- Load the cleaned dataset
- Engineer 21 features (cyclical time, interactions, city encoding)
- Drop redundant/zero-variance features automatically
- Train 4 models: Linear Regression (baseline), Ridge, Random Forest, Gradient Boosting
- Cross-validate (5-fold)
- Save best model + artifacts to `models/`
- Generate 7 plots in `outputs/`
- Print full performance comparison

---

## STEP 5 — Run the website

```bash
python app.py
```

Then open your browser and go to:
```
http://localhost:5000
```

The website will:
1. Ask for your GPS location (click Allow)
2. Fetch live pollutant data from Open-Meteo CAMS (free API, no key needed)
3. Display all 9 parameters automatically
4. When you click "Run ML Prediction":
   - Sends data to `/api/predict` on Flask server
   - Flask feeds data into your trained model
   - Returns AQI prediction + category + confidence + recommendations
   - Shows ML prediction vs EPA formula comparison

---

## STEP 6 — View the plots (optional)

Open the `outputs/` folder to see:
- `01_actual_vs_predicted.png` — how well each model predicts
- `02_feature_importance.png` — which pollutants matter most
- `03_model_comparison.png` — R², MAE, RMSE for all 4 models
- `04_residuals.png` — prediction error analysis
- `05_aqi_by_city.png` — AQI distribution per city
- `06_aqi_heatmap.png` — AQI by hour and month
- `07_correlation_matrix.png` — feature correlations

---

## TROUBLESHOOTING

**"Model not loaded" on the website:**
→ Run `python train_model.py` first

**"No data files found":**
→ Put your CSV files inside `data/raw/` folder

**"Port 5000 in use":**
→ Change `port=5000` to `port=5001` in `app.py`, then visit `http://localhost:5001`

**Location access denied in browser:**
→ Use the city search — type any city name and press Enter

**Kaggle download requires login:**
→ Sign up free at kaggle.com — the dataset is completely free

---

## WHAT MAKES THIS PROJECT UNIQUE

1. **Real data** — trained on actual CPCB/Kaggle India air quality data (not generated)
2. **Proper cleaning** — outlier detection, city-level median imputation, validation
3. **Baseline comparison** — Linear Regression baseline proves tree models are justified
4. **Consistent AQI** — same US EPA formula used in data cleaning, training, and website
5. **Full-stack** — ML model (Python/scikit-learn) + REST API (Flask) + Frontend (HTML/CSS/JS)
6. **Live data** — Open-Meteo API provides real-time pollutant readings for any city
7. **ML vs Formula** — website shows both ML prediction and direct EPA formula result for comparison
8. **Error handling** — validation at every stage, graceful fallbacks
9. **Meaningful metrics** — R², MAE, RMSE explained in plain English in output
10. **Feature justification** — correlation-based selection, cyclical encoding explained
