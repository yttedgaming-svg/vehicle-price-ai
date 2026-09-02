import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "clean_vehicle_data.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "vehicle_price_model.pkl"
)

METRICS_PATH = os.path.join(
    MODEL_DIR,
    "training_metrics.pkl"
)

os.makedirs(MODEL_DIR, exist_ok=True)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

required_columns = [
    "Brand",
    "Model",
    "Year",
    "Mileage",
    "Location",
    "Price"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        "Training dataset is missing required columns: "
        + ", ".join(missing_columns)
    )

if len(df) < 100:
    raise ValueError(
        "At least 100 cleaned records are required before model training."
    )


# --------------------------------------------------
# FEATURES AND TARGET
# --------------------------------------------------

feature_columns = [
    "Brand",
    "Model",
    "Year",
    "Mileage",
    "Location"
]

X = df[feature_columns]

y = df["Price"]


# --------------------------------------------------
# TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

categorical_features = [
    "Brand",
    "Model",
    "Location"
]

numeric_features = [
    "Year",
    "Mileage"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "num",
            "passthrough",
            numeric_features
        )
    ]
)


# --------------------------------------------------
# RANDOM FOREST MODEL
# --------------------------------------------------

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

model.fit(
    X_train,
    y_train
)


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

y_pred = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)


# --------------------------------------------------
# CALCULATE PREDICTION ERRORS
# --------------------------------------------------

absolute_errors = np.abs(
    y_test.to_numpy() - y_pred
)


# --------------------------------------------------
# PRICE-BAND FAIRNESS TOLERANCES
# --------------------------------------------------

price_bands = {

    "below_5m":
        y_pred < 5_000_000,

    "5m_to_20m":
        (
            (y_pred >= 5_000_000)
            &
            (y_pred < 20_000_000)
        ),

    "20m_and_above":
        y_pred >= 20_000_000
}


fairness_thresholds = {}


for band_name, mask in price_bands.items():

    band_errors = absolute_errors[mask]

    if len(band_errors) == 0:

        threshold = float(mae)
        sample_count = 0

    else:

        threshold = float(
            np.mean(band_errors)
        )

        sample_count = int(
            len(band_errors)
        )

    fairness_thresholds[band_name] = {

        "tolerance_lkr":
            round(threshold, 2),

        "test_records":
            sample_count
    }


# --------------------------------------------------
# SAVE TRAINING METRICS
# --------------------------------------------------

metrics = {

    "model_name":
        "Random Forest Regressor",

    "total_records":
        int(len(df)),

    "training_records":
        int(len(X_train)),

    "testing_records":
        int(len(X_test)),

    "total_brands":
        int(df["Brand"].nunique()),

    "total_models":
        int(df["Model"].nunique()),

    "total_locations":
        int(df["Location"].nunique()),

    "mae":
        round(float(mae), 2),

    "rmse":
        round(float(rmse), 2),

    "r2":
        round(float(r2), 4),

    "trained_at":
        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

    "feature_columns":
        feature_columns,

    "fairness_method":
        "Price-band tolerance based on observed test-set MAE",

    "fairness_thresholds":
        fairness_thresholds
}


# --------------------------------------------------
# SAVE MODEL AND METRICS
# --------------------------------------------------

joblib.dump(
    model,
    MODEL_PATH
)

joblib.dump(
    metrics,
    METRICS_PATH
)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print(
    "Model Training Completed"
)

print(
    f"Training records: {len(X_train)}"
)

print(
    f"Testing records: {len(X_test)}"
)

print(
    f"MAE: {mae:.2f}"
)

print(
    f"RMSE: {rmse:.2f}"
)

print(
    f"R2 Score: {r2:.4f}"
)

print(
    "\nFairness tolerances:"
)


for band_name, details in fairness_thresholds.items():

    print(
        f"{band_name}: "
        f"LKR {details['tolerance_lkr']:,.2f} "
        f"({details['test_records']} test records)"
    )


print(
    "\nModel saved successfully."
)

print(
    "Training metrics saved successfully."
)