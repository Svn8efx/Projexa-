# AirSense India — Air Quality Monitoring & ML-Based AQI Estimation

An air-quality intelligence platform that combines location-based pollutant data, machine learning, and interactive visualizations to help users understand and estimate air pollution levels across cities in India.

AirSense India integrates live pollutant data from Open-Meteo CAMS with a machine-learning pipeline trained on historical air-quality datasets. Users can explore air-quality parameters, generate ML-based AQI estimates, and compare model predictions against a formula-based calculation.

---

## Overview

Air pollution is a major environmental concern, particularly in rapidly urbanizing regions. Understanding air quality requires more than displaying a single AQI number.

AirSense India brings together data collection, preprocessing, machine learning, and a web-based interface into one platform.

The project follows a complete data science workflow:

1. Collect historical air-quality datasets.
2. Clean and preprocess pollutant measurements.
3. Engineer relevant features for machine learning.
4. Train and compare multiple regression models.
5. Select and save the best-performing model.
6. Retrieve location-based pollutant data.
7. Generate AQI estimates through a Flask API.
8. Visualize model performance and prediction results.

## Features

### Air Quality Monitoring
- Location-based air-quality data retrieval.
- Browser GPS location support.
- City search as an alternative to GPS.
- Pollutant readings retrieved through Open-Meteo CAMS.
- Display of nine air-quality parameters.

### Machine Learning
- Multiple regression models for AQI estimation.
- Linear Regression baseline.
- Ridge Regression.
- Random Forest Regressor.
- Gradient Boosting Regressor.
- Five-fold cross-validation.
- Automatic selection of the best-performing model.
- Feature engineering and feature selection.
- Saved model artifacts for application use.

### AQI Estimation
- Flask-based prediction API.
- Machine-learning-based AQI estimation.
- AQI category and associated recommendations.
- Comparison between ML predictions and formula-based AQI calculations.
- Input validation and error handling.

### Data Visualization

The training pipeline generates seven analytical visualizations:

| Visualization | Purpose |
|---|---|
| Actual vs Predicted | Evaluates prediction accuracy |
| Feature Importance | Identifies influential features |
| Model Comparison | Compares model performance |
| Residual Analysis | Examines prediction errors |
| AQI by City | Explores city-level distributions |
| AQI Heatmap | Visualizes hourly and monthly patterns |
| Correlation Matrix | Examines relationships between features |

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Frontend | HTML, CSS, JavaScript |
| Template Engine | Jinja2 |
| Air Quality Data | Open-Meteo CAMS |
| Historical Data | Kaggle / CPCB / data.gov.in |

## Project Architecture

```text
AirSense-India/
│
├── app.py
├── app.js
├── config.py
├── data_loader.py
├── train_model.py
├── index.html
├── style.css
├── requirements.txt
├── STEP_BY_STEP_GUIDE.md
│
├── data/
│   ├── raw/
│   └── processed/
│       └── air_quality_clean.csv
│
├── models/
│   ├── best_model.pkl
│   ├── random_forest.pkl
│   ├── gradient_boosting.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   ├── feature_names.pkl
│   └── model_meta.json
│
├── outputs/
│   ├── 01_actual_vs_predicted.png
│   ├── 02_feature_importance.png
│   ├── 03_model_comparison.png
│   ├── 04_residuals.png
│   ├── 05_aqi_by_city.png
│   ├── 06_aqi_heatmap.png
│   └── 07_correlation_matrix.png
│
├── templates/
│   └── index.html
│
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── app.js
```

Note: The project structure above represents the intended application layout. Generated model artifacts and processed datasets are created during the training workflow.

## Machine Learning Workflow

### 1. Data Collection

The project supports historical air-quality datasets from:

- Kaggle — Air Quality Data in India.
- Central Pollution Control Board (CPCB).
- data.gov.in.

The recommended Kaggle dataset contains historical city-level air-quality observations.

Dataset: https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

Place the downloaded CSV files inside `data/raw/`.

### 2. Data Preprocessing

The data-loading pipeline handles:

- Missing-value treatment.
- Outlier detection and removal.
- City-level median imputation.
- AQI recalculation.
- Dataset validation.
- Processed dataset generation.

### 3. Feature Engineering

The training pipeline engineers 21 features, including:

- Cyclical time features.
- Feature interactions.
- City encoding.
- Automatic removal of redundant and zero-variance features.

### 4. Model Training

Four regression models are evaluated:

| Model | Purpose |
|---|---|
| Linear Regression | Baseline comparison |
| Ridge Regression | Regularized linear model |
| Random Forest | Ensemble learning |
| Gradient Boosting | Boosted decision-tree model |

Models are evaluated using five-fold cross-validation.

Performance is compared using:
- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

The best-performing model and its associated preprocessing artifacts are saved for subsequent predictions.

## Getting Started

### Prerequisites

- Python 3.9 or later recommended.
- pip package manager.
- Historical air-quality CSV dataset.
- Internet connection for external air-quality data retrieval.

### 1. Clone the repository

```bash
git clone https://github.com/Svn8efx/airsense-india.git

cd airsense-india
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the historical air-quality dataset and place the required CSV files inside:

```text
data/raw/
```

### 5. Process the dataset

```bash
python data_loader.py
```

This generates the cleaned dataset inside `data/processed/`.

### 6. Train the machine-learning models

```bash
python train_model.py
```

This trains and evaluates the models, saves the selected model and generates analytical plots.

### 7. Start the application

```bash
python app.py
```

Open your browser:

```text
http://localhost:5000
```

The application can then retrieve location-based pollutant data and use the trained model to generate AQI estimates.

## API Reference

### Prediction Endpoint

**POST** `/api/predict`

Accepts pollutant measurements and returns the model-based AQI estimation and associated information.

The endpoint is designed to connect the browser interface with the trained machine-learning pipeline.

## Data Sources

| Source | Usage |
|---|---|
| Kaggle | Historical air-quality datasets |
| CPCB | Official Indian air-quality data |
| data.gov.in | Additional public datasets |
| Open-Meteo CAMS | Location-based atmospheric composition data |

## Important Methodology Note

The current implementation uses a US EPA-based AQI calculation for its formula-based processing and comparison.

This should not be interpreted as an official CPCB National AQI reading. The methodology should be adapted to the applicable Indian AQI standards before presenting the results as official Indian AQI measurements.

Similarly, Open-Meteo CAMS provides atmospheric model-based data, not direct readings from a local physical monitoring station.

## Future Improvements

Potential directions for extending the project:

- Integration of official CPCB AQI methodology.
- Expanded historical coverage across Indian cities.
- Time-series forecasting for future AQI trends.
- Interactive city-wise comparison dashboards.
- Improved model explainability.
- Automated dataset updates.
- Deployment as a publicly accessible web application.

## Project Goals

AirSense India aims to demonstrate how data engineering, machine learning, and web technologies can work together to make environmental data more accessible and understandable.

The project brings together the complete workflow, from raw data processing and model evaluation to API-based predictions and interactive visualization.

---

**Built with Python, Flask, Scikit-learn, and a focus on environmental data intelligence.**
