import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/clean_vehicle_data.csv")

plt.figure(figsize=(10,6))

plt.scatter(
    df["Mileage"],
    df["Price"],
    alpha=0.5
)

plt.title("Price vs Mileage")
plt.xlabel("Mileage (km)")
plt.ylabel("Price (LKR)")

plt.tight_layout()

plt.savefig("price_vs_mileage.png")

print("Chart saved successfully")