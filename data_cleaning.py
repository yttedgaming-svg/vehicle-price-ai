import pandas as pd

def report(step_name, before, after):
    removed = before - after
    print(f"{step_name:<40} {after:>6} records   (-{removed})")

# Load raw dataset
df = pd.read_excel("data/raw_vehicle_data.csv.xlsx")

print("=" * 70)
print("DATA CLEANING REPORT")
print("=" * 70)
print(f"Original Records: {len(df)}")
print()

# Remove Negotiable price
before = len(df)
df = df[df["Price"] != "Negotiable"]
report("After removing Negotiable prices", before, len(df))

# Clean Price
df["Price"] = (
    df["Price"]
    .astype(str)
    .str.replace("Rs.", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

before = len(df)
df = df.dropna(subset=["Price"])
report("After removing invalid Price", before, len(df))

# Clean Mileage
df["Mileage"] = (
    df["Mileage"]
    .astype(str)
    .str.replace("km", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

df["Mileage"] = pd.to_numeric(df["Mileage"], errors="coerce")

before = len(df)
df = df.dropna(subset=["Mileage"])
report("After removing invalid Mileage", before, len(df))

# Clean Year
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

before = len(df)
df = df.dropna(subset=["Year"])
report("After removing invalid Year", before, len(df))

df["Year"] = df["Year"].astype(int)

before = len(df)
df = df[(df["Year"] >= 1970) & (df["Year"] <= 2026)]
report("After removing unrealistic Years", before, len(df))

before = len(df)
df = df[(df["Price"] >= 500000) & (df["Price"] <= 250000000)]
report("After removing unrealistic Prices", before, len(df))

before = len(df)
df = df[(df["Mileage"] >= 0) & (df["Mileage"] <= 1000000)]
report("After removing unrealistic Mileage", before, len(df))

# Extract Brand and Model
df["Brand"] = df["Title"].astype(str).str.split().str[0]
df["Model"] = (
    df["Title"]
    .astype(str)
    .str.split()
    .str[1:]
    .str.join(" ")
)

before = len(df)
df = df.drop_duplicates()
report("After removing duplicates", before, len(df))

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

print("\n" + "=" * 70)
print("CLEANING COMPLETED")
print("=" * 70)
print(f"Final Records : {len(df)}")
print(f"Total Removed : {2600 - len(df) if len(df) <= 2600 else 'See original count'}")

print("\nMissing Values:")
print(df.isnull().sum())