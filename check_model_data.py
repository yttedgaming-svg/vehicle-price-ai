import pandas as pd

df = pd.read_csv("data/clean_vehicle_data.csv")

print("\nLand Cruiser Prado records:")
print(df[df["Model"].str.contains("Land Cruiser Prado", case=False, na=False)])

print("\nAverage price by model:")
print(
    df.groupby(["Brand", "Model"])["Price"]
    .agg(["count", "min", "mean", "max"])
    .sort_values("mean", ascending=False)
)

print("\nPossible high price outliers:")
print(
    df[df["Price"] > 80000000][
        ["Brand", "Model", "Year", "Mileage", "Location", "Price"]
    ]
)