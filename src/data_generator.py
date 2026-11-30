"""Synthetic clinical dataset generator for healthcare risk stratification."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_patient_records(
    n_patients: int = 1000, seed: int = 42, output_csv: str | None = None
) -> pd.DataFrame:
    """Generate realistic synthetic patient demographics, history, and clinical indicators."""
    rng = np.random.default_rng(seed)

    patient_id = [f"PT-{10000 + i}" for i in range(n_patients)]
    age = rng.integers(22, 88, size=n_patients)
    gender = rng.choice(["Female", "Male"], size=n_patients, p=[0.52, 0.48])
    bmi = np.round(np.clip(rng.normal(27.2, 5.1, size=n_patients), 16.5, 48.0), 1)

    diabetes = rng.binomial(1, np.clip(0.12 + (age - 30) * 0.004, 0.05, 0.55))
    hypertension = rng.binomial(1, np.clip(0.18 + (age - 30) * 0.006, 0.08, 0.70))
    smoker = rng.binomial(1, 0.24, size=n_patients)
    prior_admissions = rng.poisson(0.7 + 0.6 * diabetes + 0.5 * hypertension)

    systolic_bp = np.round(
        np.clip(
            112 + 0.35 * age + 18 * hypertension + rng.normal(0, 11, size=n_patients),
            85,
            210,
        ),
        1,
    )
    cholesterol = np.round(
        np.clip(175 + 0.45 * age + 1.8 * (bmi - 25) + rng.normal(0, 26, size=n_patients), 110, 340),
        1,
    )
    hba1c = np.round(
        np.clip(5.2 + 1.9 * diabetes + 0.04 * (bmi - 25) + rng.normal(0, 0.5, size=n_patients), 4.2, 13.5),
        2,
    )
    creatinine = np.round(
        np.clip(0.85 + 0.006 * age + 0.22 * hypertension + rng.normal(0, 0.2, size=n_patients), 0.4, 3.8),
        2,
    )

    # Underlying risk logit
    logit = (
        -4.2
        + 0.038 * (age - 45)
        + 0.045 * (bmi - 25)
        + 0.75 * diabetes
        + 0.65 * hypertension
        + 0.45 * smoker
        + 0.35 * prior_admissions
        + 0.015 * (systolic_bp - 120)
        + 0.32 * (hba1c - 5.5)
    )
    risk_prob = 1.0 / (1.0 + np.exp(-logit))
    high_risk_event = rng.binomial(1, risk_prob)

    # Follow-up time in days (shorter on average when event occurs)
    followup_days = np.where(
        high_risk_event == 1,
        rng.integers(30, 540, size=n_patients),
        rng.integers(180, 730, size=n_patients),
    )

    df = pd.DataFrame(
        {
            "patient_id": patient_id,
            "age": age,
            "gender": gender,
            "bmi": bmi,
            "diabetes": diabetes,
            "hypertension": hypertension,
            "smoker": smoker,
            "prior_admissions": prior_admissions,
            "systolic_bp": systolic_bp,
            "cholesterol": cholesterol,
            "hba1c": hba1c,
            "creatinine": creatinine,
            "followup_days": followup_days,
            "adverse_event": high_risk_event,
        }
    )

    # Inject ~3% missing values in clinical indicators to test preprocessing
    for col in ("bmi", "cholesterol", "hba1c"):
        mask = rng.random(n_patients) < 0.03
        df.loc[mask, col] = np.nan

    if output_csv:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df
