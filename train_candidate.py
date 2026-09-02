import argparse
import os

from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer

from sklearn.ensemble import (
    RandomForestRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import (
    train_test_split
)

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder
)


# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()


parser.add_argument(
    "--data",
    required=True
)


parser.add_argument(
    "--model-out",
    required=True
)


parser.add_argument(
    "--metrics-out",
    required=True
)


args = parser.parse_args()


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(
    args.data
)


required_columns = [
    "Brand",
    "Model",
    "Year",
    "Mileage",
    "Location",
    "Price"
]


missing = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing:

    raise ValueError(
        "Missing cleaned columns: "
        +
        ", ".join(
            missing
        )
    )


# ============================================================
# FEATURES
# ============================================================

X = df[
    [
        "Brand",
        "Model",
        "Year",
        "Mileage",
        "Location"
    ]
]


# ============================================================
# TARGET
# ============================================================

y = df[
    "Price"
]


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
)


# ============================================================
# PREPROCESSOR
# ============================================================

preprocessor = ColumnTransformer(
    [

        (
            "cat",

            OneHotEncoder(
                handle_unknown="ignore"
            ),

            [
                "Brand",
                "Model",
                "Location"
            ]
        ),

        (
            "num",

            "passthrough",

            [
                "Year",
                "Mileage"
            ]
        )
    ]
)


# ============================================================
# RANDOM FOREST
# ============================================================

model = Pipeline(
    [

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


# ============================================================
# TRAIN
# ============================================================

model.fit(
    X_train,
    y_train
)


# ============================================================
# PREDICT
# ============================================================

predictions = model.predict(
    X_test
)


# ============================================================
# ERROR VALUES
# ============================================================

errors = np.abs(
    y_test.to_numpy()
    -
    predictions
)


# ============================================================
# PERFORMANCE METRICS
# ============================================================

mae = mean_absolute_error(
    y_test,
    predictions
)


rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)


r2 = r2_score(
    y_test,
    predictions
)


# ============================================================
# PRICE BAND DEFINITIONS
# ============================================================

bands = {

    "below_5m":
        predictions
        < 5_000_000,

    "5m_to_20m":
        (
            predictions
            >= 5_000_000
        )
        &
        (
            predictions
            < 20_000_000
        ),

    "20m_and_above":
        predictions
        >= 20_000_000
}


thresholds = {}


# ============================================================
# CALCULATE FAIRNESS TOLERANCE
# ============================================================

for name, mask in bands.items():

    band_errors = errors[
        mask
    ]


    if len(
        band_errors
    ):

        threshold = float(
            np.mean(
                band_errors
            )
        )

    else:

        threshold = float(
            mae
        )


    thresholds[
        name
    ] = {

        "tolerance_lkr":
            round(
                threshold,
                2
            ),

        "test_records":
            int(
                len(
                    band_errors
                )
            )
    }


# ============================================================
# METRICS DICTIONARY
# ============================================================

metrics = {

    "model_name":
        "Random Forest Regressor",

    "total_records":
        int(
            len(df)
        ),

    "training_records":
        int(
            len(X_train)
        ),

    "testing_records":
        int(
            len(X_test)
        ),

    "total_brands":
        int(
            df[
                "Brand"
            ].nunique()
        ),

    "total_models":
        int(
            df[
                "Model"
            ].nunique()
        ),

    "total_locations":
        int(
            df[
                "Location"
            ].nunique()
        ),

    "mae":
        round(
            float(mae),
            2
        ),

    "rmse":
        round(
            float(rmse),
            2
        ),

    "r2":
        round(
            float(r2),
            4
        ),

    "trained_at":
        datetime.now()
        .strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

    "feature_columns":
        [
            "Brand",
            "Model",
            "Year",
            "Mileage",
            "Location"
        ],

    "fairness_method":
        "Price-band tolerance based on observed test-set MAE",

    "fairness_thresholds":
        thresholds
}


# ============================================================
# CREATE MODEL OUTPUT FOLDER
# ============================================================

os.makedirs(
    os.path.dirname(
        args.model_out
    ),
    exist_ok=True
)


# ============================================================
# SAVE CANDIDATE MODEL
# ============================================================

joblib.dump(
    model,
    args.model_out
)


# ============================================================
# SAVE CANDIDATE METRICS
# ============================================================

joblib.dump(
    metrics,
    args.metrics_out
)


# ============================================================
# OUTPUT
# ============================================================

print(
    metrics
)