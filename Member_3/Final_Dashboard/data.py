"""Common data loading for all project dashboards."""

from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data" / "causal_impact_data.csv"

RENAME = {
    "Property ID": "Property ID",
    "Area (sqft)": "Area",
    "Age (Years)": "Age",
    "Distance to City Centre (km)": "Distance",
    "Price (INR)": "Price",
    "Floor Number": "Floor",
    "Property Type": "Type",
    "Observation Date": "Date",
    "Observation Time": "Time"
}


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}"
        )

    if DATA_PATH.suffix.lower() == ".xlsx":
        df = pd.read_excel(DATA_PATH)
    else:
        df = pd.read_csv(DATA_PATH)

    df.columns = [
        str(c).replace("\ufeff", "").replace("ï»¿", "").strip()
        for c in df.columns
    ]

    df = df.rename(columns=RENAME)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Area"] = pd.to_numeric(df["Area"], errors="coerce")
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

    df = df.dropna(subset=["Date", "Price", "Area"])
    df = df[df["Area"] > 0]

    df["Price_Cr"] = df["Price"] / 1e7
    df["PPSF"] = df["Price"] / df["Area"]
    df["log_ppsf"] = np.log(df["PPSF"])
    df["Month"] = df["Date"].dt.month

    df["Age_Bucket"] = pd.cut(
        df["Age"],
        [-1, 5, 10, 20, 30],
        labels=["0-5", "6-10", "11-20", "21-30"]
    )

    df["Area_Bucket"] = pd.cut(
        df["Area"],
        [0, 1000, 1500, 2000, 3000],
        labels=["<1000", "1000-1500", "1500-2000", "2000+"]
    )

    return df
