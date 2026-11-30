# Healthcare Analytics and Predictive Risk Stratification

An end-to-end healthcare analytics, predictive modeling, and survival analysis pipeline built with **Python**, **Pandas**, **NumPy**, **scikit-learn**, and **Matplotlib**, with Tableau-ready CSV exports for interactive dashboards.

## Features
- **Synthetic Clinical Dataset Generator:** Creates realistic patient records with demographics, medical history, clinical indicators, follow-up duration, and adverse event outcomes (including missing values to exercise cleaning).
- **Data Preprocessing & Feature Engineering (`Pandas` / `NumPy`):** Median/mode imputation, outlier clipping, comorbidity scoring, age grouping, and metabolic risk indexing.
- **Predictive Risk Modeling (`scikit-learn`):** Trains and compares Logistic Regression, Random Forest, and Gradient Boosting classifiers using ROC-AUC, precision, recall, and F1 score, then stratifies patients into `Low`, `Medium`, and `High` risk tiers.
- **Survival Analysis:** Computes Kaplan-Meier survival curves stratified by predicted risk tier.
- **Visualization & Tableau Export:** Saves Matplotlib charts (`roc_curves.png`, `feature_importance.png`, `kaplan_meier_survival.png`) and Tableau-ready datasets (`patient_risk_dashboard.csv`, `survival_curves.csv`).

## Project Structure
```text
healthcare-analytics-risk-stratification/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── risk_models.py
│   ├── survival_analysis.py
│   └── main.py
└── tests/
    └── test_healthcare_pipeline.py
```

## Setup & Usage
```bash
pip install -r requirements.txt
python -m src.main --patients 1000
```

Run tests:
```bash
python -m unittest discover -s tests -v
```
