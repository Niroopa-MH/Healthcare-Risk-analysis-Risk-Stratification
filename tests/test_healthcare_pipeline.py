"""Unit tests for Healthcare Analytics and Predictive Risk Stratification."""

import unittest

from src.data_generator import generate_patient_records
from src.preprocessing import preprocess_and_engineer
from src.risk_models import train_and_evaluate_models
from src.survival_analysis import stratified_survival_curves


class TestHealthcarePipeline(unittest.TestCase):
    def test_end_to_end_pipeline(self):
        raw = generate_patient_records(n_patients=300, seed=123)
        cleaned = preprocess_and_engineer(raw)

        self.assertEqual(cleaned.isna().sum().sum(), 0)
        self.assertIn("comorbidity_score", cleaned.columns)
        self.assertIn("metabolic_risk_index", cleaned.columns)

        evaluations, scored = train_and_evaluate_models(cleaned, random_state=123)
        best_auc = max(e.roc_auc for e in evaluations)
        self.assertGreater(best_auc, 0.70)
        self.assertIn("risk_tier", scored.columns)

        survival_df = stratified_survival_curves(scored)
        self.assertFalse(survival_df.empty)
        self.assertTrue((survival_df["survival_probability"] <= 1.0).all())
        self.assertTrue((survival_df["survival_probability"] >= 0.0).all())


if __name__ == "__main__":
    unittest.main()
