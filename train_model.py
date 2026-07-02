import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load cleaned dataset
df = pd.read_csv("data/clean_vehicle_data.csv")

# Features and target
X = df[["Brand", "Model", "Year", "Mileage", "Location"]]
y = df["Price"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Categorical + numeric columns
categorical_features = ["Brand", "Model", "Location"]
numeric_features = ["Year", "Mileage"]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

# Model pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=200, random_state=42))
    ]
)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("Model Training Completed")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save model
joblib.dump(model, "models/vehicle_price_model.pkl")

print("Model saved successfully: models/vehicle_price_model.pkl")

# Save training metrics
metrics = {
    "total_records": len(df),
    "total_brands": df["Brand"].nunique(),
    "total_models": df["Model"].nunique(),
    "mae": round(mae, 2),
    "rmse": round(rmse, 2),
    "r2": round(r2, 4)
}

joblib.dump(metrics, "models/training_metrics.pkl")

print("Training metrics saved successfully.")