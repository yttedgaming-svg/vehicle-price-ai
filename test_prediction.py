import joblib
import pandas as pd

model = joblib.load("models/vehicle_price_model.pkl")

vehicle = pd.DataFrame({
    "Brand": ["Toyota"],
    "Model": ["Vitz"],
    "Year": [2016],
    "Mileage": [90000],
    "Location": ["Colombo"]
})

predicted_price = model.predict(vehicle)

print("Predicted Price: Rs.", round(predicted_price[0]))