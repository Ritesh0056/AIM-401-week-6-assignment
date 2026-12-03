"""
AIM 401 - Week 6 Individual Assignment
PulseCare Health Systems
Student: Ritesh Shrestha
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA_FILE = Path("Synthetic_patient-HealthCare-Monitoring_dataset.csv")
SPO2_THRESHOLD = 90
FEVER_THRESHOLD = 37.5


def load_dataset(path=DATA_FILE):
    """Load the assignment CSV file."""
    return pd.read_csv(path)


def missing_value_report(df):
    """Count NaN values and blank text cells in every column."""
    nan_counts = df.isna().sum()
    blank_counts = pd.Series(0, index=df.columns, dtype="int64")

    for column in df.select_dtypes(include="object").columns:
        blank_counts[column] = df[column].astype(str).str.strip().eq("").sum()

    return nan_counts + blank_counts


def high_risk_counts(df):
    """Return the three Task 2 counts."""
    fall_count = (
        df["Fall Detection"].astype(str).str.strip().str.casefold().eq("yes").sum()
    )
    low_spo2_count = (df["SpO2 Level (%)"] < SPO2_THRESHOLD).sum()
    abnormal_hr_count = (
        df["Heart Rate Alert"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("ABNORMAL")
        .sum()
    )

    return int(fall_count), int(low_spo2_count), int(abnormal_hr_count)


def disease_averages(df):
    """Average heart rate and temperature by predicted disease."""
    return (
        df.groupby("Predicted Disease")[
            ["Heart Rate (bpm)", "Body Temperature (°C)"]
        ]
        .mean()
        .round(2)
    )


def add_fever_status(df):
    """Create Fever_Status using the > 37.5°C rule."""
    result = df.copy()
    result["Fever_Status"] = np.where(
        result["Body Temperature (°C)"] > FEVER_THRESHOLD,
        "Fever",
        "Normal",
    )
    return result


def main():
    df = load_dataset()

    print("TASK 1 - DATASET INSPECTION")
    print(df.head().to_string(index=False))
    print(f"\nRows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")

    missing = missing_value_report(df)
    print("\nMissing / blank values per column:")
    print(missing.to_string())
    print("Total missing / blank values:", int(missing.sum()))

    print("\nTASK 2 - HIGH-RISK GROUPS")
    falls, low_spo2, abnormal_hr = high_risk_counts(df)
    print(f"Fall cases: {falls:,}")
    print(f"SpO2 below 90%: {low_spo2:,}")
    print(f"ABNORMAL heart-rate alerts: {abnormal_hr:,}")

    print("\nTASK 3 - GROUPING AND TRANSFORMATION")
    print(disease_averages(df).to_string())

    df = add_fever_status(df)
    fever_count = int((df["Fever_Status"] == "Fever").sum())
    print(f"\nFever patients: {fever_count:,}")
    print("\nPatients per Predicted Disease:")
    print(df["Predicted Disease"].value_counts().to_string())


if __name__ == "__main__":
    main()
