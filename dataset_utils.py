import os
import pandas as pd


RAW_REQUIRED_COLUMNS = [
    "Title",
    "Price",
    "Year",
    "Location",
    "Mileage"
]


def load_vehicle_file(path):

    extension = os.path.splitext(
        path
    )[1].lower()

    if extension == ".csv":

        return pd.read_csv(
            path
        )

    if extension in {
        ".xlsx",
        ".xls"
    }:

        return pd.read_excel(
            path
        )

    raise ValueError(
        "Only CSV and Excel (.xlsx/.xls) datasets are supported."
    )


def clean_vehicle_dataframe(df):

    missing = [
        column
        for column in RAW_REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            "Missing required column(s): "
            +
            ", ".join(
                missing
            )
        )


    original_records = len(
        df
    )

    clean = df.copy()


    # --------------------------------------------------------
    # CLEAN PRICE
    # --------------------------------------------------------

    clean = clean[
        clean["Price"]
        .astype(str)
        .str.strip()
        .str.lower()
        != "negotiable"
    ]


    clean["Price"] = (
        clean["Price"]
        .astype(str)
        .str.replace(
            "Rs.",
            "",
            regex=False
        )
        .str.replace(
            ",",
            "",
            regex=False
        )
        .str.strip()
    )


    clean["Price"] = pd.to_numeric(
        clean["Price"],
        errors="coerce"
    )


    # --------------------------------------------------------
    # CLEAN MILEAGE
    # --------------------------------------------------------

    clean["Mileage"] = (
        clean["Mileage"]
        .astype(str)
        .str.replace(
            "km",
            "",
            regex=False
        )
        .str.replace(
            ",",
            "",
            regex=False
        )
        .str.strip()
    )


    clean["Mileage"] = pd.to_numeric(
        clean["Mileage"],
        errors="coerce"
    )


    # --------------------------------------------------------
    # CLEAN YEAR
    # --------------------------------------------------------

    clean["Year"] = pd.to_numeric(
        clean["Year"],
        errors="coerce"
    )


    # --------------------------------------------------------
    # REMOVE INVALID / MISSING VALUES
    # --------------------------------------------------------

    clean = clean.dropna(
        subset=[
            "Title",
            "Price",
            "Mileage",
            "Year",
            "Location"
        ]
    )


    clean["Year"] = (
        clean["Year"]
        .astype(int)
    )


    clean = clean[
        (
            clean["Year"]
            >= 1970
        )
        &
        (
            clean["Year"]
            <= 2026
        )
    ]


    clean = clean[
        (
            clean["Price"]
            >= 500_000
        )
        &
        (
            clean["Price"]
            <= 250_000_000
        )
    ]


    clean = clean[
        (
            clean["Mileage"]
            >= 0
        )
        &
        (
            clean["Mileage"]
            <= 1_000_000
        )
    ]


    # --------------------------------------------------------
    # CLEAN TEXT
    # --------------------------------------------------------

    clean["Title"] = (
        clean["Title"]
        .astype(str)
        .str.strip()
    )


    clean["Location"] = (
        clean["Location"]
        .astype(str)
        .str.strip()
    )


    # --------------------------------------------------------
    # CREATE BRAND + MODEL
    # --------------------------------------------------------

    clean["Brand"] = (
        clean["Title"]
        .str.split()
        .str[0]
    )


    clean["Model"] = (
        clean["Title"]
        .str.split()
        .str[1:]
        .str.join(" ")
    )


    clean = clean[
        (
            clean["Brand"]
            .str.len()
            > 0
        )
        &
        (
            clean["Model"]
            .str.len()
            > 0
        )
    ]


    # --------------------------------------------------------
    # REMOVE DUPLICATES
    # --------------------------------------------------------

    before_duplicates = len(
        clean
    )

    clean = clean.drop_duplicates()

    duplicates_removed = (
        before_duplicates
        -
        len(clean)
    )


    # --------------------------------------------------------
    # KEEP REQUIRED COLUMNS
    # --------------------------------------------------------

    desired_columns = [
        "Title",
        "Brand",
        "Model",
        "Year",
        "Mileage",
        "Location",
        "Price"
    ]


    if "Posted_Date" in clean.columns:

        desired_columns.append(
            "Posted_Date"
        )


    clean = clean[
        desired_columns
    ]


    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    report = {

        "original_records":
            int(
                original_records
            ),

        "clean_records":
            int(
                len(clean)
            ),

        "removed_records":
            int(
                original_records
                -
                len(clean)
            ),

        "duplicates_removed":
            int(
                duplicates_removed
            ),

        "missing_values":
            int(
                clean.isnull()
                .sum()
                .sum()
            ),

        "total_brands":
            int(
                clean[
                    "Brand"
                ].nunique()
            ),

        "total_models":
            int(
                clean[
                    "Model"
                ].nunique()
            ),

        "total_locations":
            int(
                clean[
                    "Location"
                ].nunique()
            )
    }


    # --------------------------------------------------------
    # MINIMUM DATASET SIZE
    # --------------------------------------------------------

    if len(clean) < 100:

        raise ValueError(
            f"Only {len(clean)} valid records remain after cleaning. "
            "At least 100 are required."
        )


    return (
        clean,
        report
    )