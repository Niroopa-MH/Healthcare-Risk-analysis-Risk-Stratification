# 🏥 Healthcare Analytics & Predictive Risk Stratification

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Pipeline-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Risk%20Models-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Tableau](https://img.shields.io/badge/Tableau-Dashboard%20Ready-E97627?style=for-the-badge&logo=tableau&logoColor=white)

> **End-to-end clinical data pipeline, predictive risk modeling, and survival analysis** built with **Python**, **Pandas**, **NumPy**, **scikit-learn**, and **Matplotlib**, exporting Tableau-ready datasets for interactive healthcare reporting.

---

## ✨ Key Highlights

- **🧹 Clinical Data Preprocessing:** Handles missing values via median/mode imputation, clips clinical outliers, and engineers domain features (`comorbidity_score`, `metabolic_risk_index`, `age_group`).
- **🤖 Multi-Model Risk Stratification:** Trains and benchmarks **Logistic Regression**, **Random Forest**, and **Gradient Boosting** classifiers using ROC-AUC, Precision, Recall, and F1 score, then segments patients into **Low**, **Medium**, and **High** risk tiers.
- **📈 Kaplan-Meier Survival Analysis:** Computes stratified event-free survival curves across predicted risk tiers to quantify longitudinal patient outcomes.
- **📊 Visualization & Tableau Exports:** Generates publication-ready Matplotlib charts and clean CSV exports tailored for interactive Tableau dashboards.

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    A["Synthetic Clinical Records"] --> B["Cleaning & Feature Engineering (Pandas / NumPy)"]
    B --> C["ML Benchmarking (LogReg / RF / GB)"]
    C -->|"Low / Medium / High"| D["Kaplan-Meier Survival Analysis"]
    C --> E["Matplotlib Charts (ROC & Feature Importance)"]
    D --> F["Tableau-Ready CSV Exports"]
```

---

## 📁 Project Structure

```text
healthcare-analytics-risk-stratification/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data_generator.py       # Synthetic demographics, medical history & clinical indicators
│   ├── preprocessing.py        # Imputation, outlier clipping & clinical feature engineering
│   ├── risk_models.py          # Model training, ROC-AUC evaluation & risk tiering
│   ├── survival_analysis.py    # Stratified Kaplan-Meier survival curve estimator
│   └── main.py                 # End-to-end pipeline, charts & Tableau CSV exporter
└── tests/
    └── test_healthcare_pipeline.py
```

---

## 🚀 Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the End-to-End Pipeline
```bash
python -m src.main --patients 1000
```

Generated artifacts:
- `data/raw/patient_records.csv` & `data/processed/cleaned_patients.csv`
- `outputs/charts/roc_curves.png`
- `outputs/charts/feature_importance.png`
- `outputs/charts/kaplan_meier_survival.png`
- `outputs/tableau/patient_risk_dashboard.csv`
- `outputs/tableau/survival_curves.csv`

### 3. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Data Engineering** | Pandas, NumPy |
| **Machine Learning** | `scikit-learn` (Logistic Regression, Random Forest, Gradient Boosting) |
| **Survival Analysis** | Custom NumPy Kaplan-Meier Estimator |
| **Visualization & BI** | Matplotlib, Tableau (CSV export) |

---

## 👩‍💻 Author

**Niroopa M.H.**  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/niroopa-mh-33197932b)
[![GitHub](https://img.shields.io/badge/GitHub-Niroopa--MH-181717?style=flat-square&logo=github)](https://github.com/Niroopa-MH)
