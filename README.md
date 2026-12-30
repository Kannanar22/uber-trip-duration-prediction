# Uber-Style Trip Duration Prediction — Polynomial Regression

A self-contained educational machine learning project demonstrating why polynomial regression can outperform a straight-line model when trip duration changes nonlinearly with distance and traffic.

**Data note:** Every trip is synthetic. This is not Uber proprietary data or a description of Uber's production systems.

## Features
- Reproducible raw dataset with deliberate data-quality issues.
- Separate cleaning pipeline and raw/cleaned CSV artifacts.
- EDA distributions and distance-duration plots by traffic condition.
- Plain linear baseline compared with polynomial regression.
- Polynomial degree selected by validation RMSE (degrees 1–5).
- Held-out test MAE, RMSE and R².
- Test residual plot and predicted-vs-actual plot.
- Streamlit dashboard with raw/cleaned dataset inspection and interactive predictions.

## Project structure
```text
uber_polynomial_trip_duration/
├── app.py
├── generate_data.py
├── cleaning.py
├── eda.py
├── model.py
├── requirements.txt
├── README.md
├── data/
│   ├── uber_trips_raw.csv
│   └── uber_trips_clean.csv
├── artifacts/
│   ├── polynomial_model.pkl
│   ├── linear_baseline.pkl
│   └── metrics.json
└── reports/
    ├── cleaning_audit.csv
    ├── summary_statistics.csv
    ├── eda_interpretation.txt
    ├── distance_distribution.png
    ├── duration_distribution.png
    ├── distance_vs_duration.png
    ├── traffic_distance_curves.png
    ├── degree_validation.csv
    ├── model_comparison.csv
    ├── test_predictions.csv
    ├── predicted_vs_actual.png
    └── residual_plot.png
```

## Install and run
Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python generate_data.py
python cleaning.py
python eda.py
python model.py
streamlit run app.py
```

The ZIP includes generated datasets, reports and saved models so the dashboard can start immediately after installing dependencies. Run the commands above to reproduce the pipeline from scratch.

## Data cleaning policy
1. Remove exact duplicate rows.
2. Trim and standardize traffic and time-of-day labels.
3. Convert distance and duration to numeric values; set non-positive measurements to missing.
4. Remove extreme/corrupted records above 60 km or 240 minutes.
5. Drop rows with missing target duration; target values are not imputed.
6. Median-impute missing trip distance.
7. Drop rows with missing traffic or time category.
8. Keep one record per trip ID.

Every operation is recorded in `reports/cleaning_audit.csv`. The limits are transparent teaching rules for the intentionally corrupted synthetic records; real trip data requires domain review before removing extremes.

## Modeling
- Train/test split: 80/20, random_state=20261229.
- A validation split is taken only from the training portion.
- Candidate polynomial degrees 1–5 are compared using validation RMSE.
- The lowest-validation-RMSE degree is refit on the complete training portion.
- Categorical traffic and time-of-day variables are one-hot encoded.
- Polynomial expansion is applied after encoding. This creates distance powers and interactions with traffic/time categories, allowing traffic-specific nonlinear curves.
- The plain linear baseline uses degree 1 with the same input features.
- Final MAE, RMSE and R² are reported on the untouched test set.

## Interpretation
The synthetic data generator contains a distance-squared term multiplied by a traffic factor. Heavy traffic therefore increases the nonlinear distance penalty. PolynomialFeatures allows the model to represent curved relationships and category interactions; the validation procedure selects complexity without looking at the test set.

## Limitations
Synthetic data is deliberately structured to demonstrate nonlinear modeling. Real journey duration also depends on route geometry, road class, weather, incidents, stops, driver behavior and live traffic. Random splits may not represent future trips; a real deployment should use time-based validation, monitor drift, and retrain on representative operational data.
