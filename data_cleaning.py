import pandas as pd

# Load raw dataset
df = pd.read_excel("data/raw_vehicle_data.csv.xlsx")

print("Original Records:", len(df))

# Remove rows with Negotiable price
df = df[df["Price"] != "Negotiable"]
print("After removing Negotiable prices:", len(df))

# Clean Price
df["Price"] = (
    df["Price"]
    .astype(str)
    .str.replace("Rs.", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
print("After converting Price:", len(df))

# Remove invalid/missing prices
df = df.dropna(subset=["Price"])
print("After removing invalid Price:", len(df))

# Clean Mileage
df["Mileage"] = (
    df["Mileage"]
    .astype(str)
    .str.replace("km", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

df["Mileage"] = pd.to_numeric(df["Mileage"], errors="coerce")
print("After converting Mileage:", len(df))

# Remove invalid/missing mileage
df = df.dropna(subset=["Mileage"])
print("After removing invalid Mileage:", len(df))

# Convert Year
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df = df.dropna(subset=["Year"])
df["Year"] = df["Year"].astype(int)
print("After cleaning Year:", len(df))

# Remove unrealistic years
df = df[(df["Year"] >= 1990) & (df["Year"] <= 2026)]
print("After removing unrealistic Years:", len(df))

# Remove unrealistic prices
df = df[(df["Price"] >= 500000) & (df["Price"] <= 250000000)]
print("After removing unrealistic Prices:", len(df))

# Remove unrealistic mileage
df = df[(df["Mileage"] >= 0) & (df["Mileage"] <= 1000000)]
print("After removing unrealistic Mileage:", len(df))

# Extract Brand and Model
df["Brand"] = df["Title"].astype(str).str.split().str[0]
df["Model"] = df["Title"].astype(str).str.split().str[1]

# Remove exact duplicates only
df = df.drop_duplicates()
print("After removing exact duplicates:", len(df))

# Reorder columns
df = df[
    [
        "Title",
        "Brand",
        "Model",
        "Year",
        "Mileage",
        "Location",
        "Price",
        "Posted_Date"
    ]
]

# Save cleaned dataset
df.to_csv("data/clean_vehicle_data.csv", index=False)

print("\nCleaning completed successfully.")
print("Final Records:", len(df))
print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())