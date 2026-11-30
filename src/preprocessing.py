"""Data cleaning and feature engineering pipeline using Pandas and NumPy."""

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "age",
    "gender_male",
    "bmi",
    "diabetes",
    "hypertension",
    "smoker",
    "prior_admissions",
    "systolic_bp",
    "cholesterol",
    "hba1c",
    "creatinine",
    "comorbidity_score",
    "metabolic_risk_index",
]


def preprocess_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, clip outliers, and engineer clinical risk features."""
    cleaned = df.copy()

    # Impute numeric clinical indicators with median
    numeric_cols = [
        "age",
        "bmi",
        "prior_admissions",
        "systolic_bp",
        "cholesterol",
        "hba1c",
        "creatinine",
    ]
    for col in numeric_cols:
        cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    cleaned["gender"] = cleaned["gender"].fillna(cleaned["gender"].mode()[0])
    cleaned["gender_male"] = (cleaned["gender"] == "Male").astype(int)

    # Clip extreme clinical outliers
    cleaned["bmi"] = cleaned["bmi"].clip(15.0, 50.0)
    cleaned["systolic_bp"] = cleaned["systolic_bp"].clip(80.0, 220.0)
    cleaned["cholesterol"] = cleaned["cholesterol"].clip(100.0, 360.0)

    # Engineered features
    cleaned["comorbidity_score"] = (
        cleaned["diabetes"]
        + cleaned["hypertension"]
        + cleaned["smoker"]
        + (cleaned["prior_admissions"] >= 2).astype(int)
    )
    cleaned["metabolic_risk_index"] = np.round(
        (cleaned["bmi"] / 25.0)
        + (cleaned["hba1c"] / 6.0)
        + (cleaned["systolic_bp"] / 120.0),
        3,
    )
    cleaned["age_group"] = pd.cut(
        cleaned["age"],
        bins=[0, 39, 59, 120],
        labels=["Young Adult (<40)", "Middle-Aged (40-59)", "Senior (60+)"],
    )

    return cleaned
