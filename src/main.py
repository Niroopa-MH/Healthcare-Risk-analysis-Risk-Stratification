"""End-to-end Healthcare Analytics & Risk Stratification runner."""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from src.data_generator import generate_patient_records
from src.preprocessing import FEATURE_COLUMNS, preprocess_and_engineer
from src.risk_models import train_and_evaluate_models
from src.survival_analysis import stratified_survival_curves


def save_visualizations(
    evaluations,
    scored_df: pd.DataFrame,
    survival_df: pd.DataFrame,
    charts_dir: Path,
) -> None:
    """Generate Matplotlib evaluation, feature importance, and survival charts."""
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. ROC Curves
    fig, ax = plt.subplots(figsize=(7, 5))
    for ev in evaluations:
        ax.plot(ev.fpr, ev.tpr, label=f"{ev.name} (AUC = {ev.roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6)
    ax.set_title("ROC Curves: Predictive Risk Models")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(charts_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    # 2. Feature Importance (from Random Forest or Gradient Boosting)
    tree_eval = next(
        (e for e in evaluations if hasattr(e.estimator, "feature_importances_")), None
    )
    if tree_eval is not None:
        importances = pd.Series(
            tree_eval.estimator.feature_importances_, index=FEATURE_COLUMNS
        ).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(8, 5))
        importances.plot(kind="barh", ax=ax, color="#2a7b88")
        ax.set_title(f"Clinical Feature Importance ({tree_eval.name})")
        ax.set_xlabel("Relative Importance")
        fig.tight_layout()
        fig.savefig(charts_dir / "feature_importance.png", dpi=150)
        plt.close(fig)

    # 3. Kaplan-Meier Survival Curves
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"Low": "#2ca02c", "Medium": "#ff7f0e", "High": "#d62728"}
    for tier in ("Low", "Medium", "High"):
        sub = survival_df[survival_df["risk_tier"] == tier]
        if not sub.empty:
            ax.step(
                sub["time_days"],
                sub["survival_probability"],
                where="post",
                label=f"{tier} Risk",
                color=colors[tier],
            )
    ax.set_title("Kaplan-Meier Survival Curves by Risk Tier")
    ax.set_xlabel("Follow-Up Time (Days)")
    ax.set_ylabel("Event-Free Survival Probability")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(charts_dir / "kaplan_meier_survival.png", dpi=150)
    plt.close(fig)


def run_pipeline(n_patients: int = 1000, base_dir: str = ".") -> None:
    root = Path(base_dir)
    raw_path = root / "data" / "raw" / "patient_records.csv"
    processed_path = root / "data" / "processed" / "cleaned_patients.csv"
    tableau_dir = root / "outputs" / "tableau"
    charts_dir = root / "outputs" / "charts"

    raw_df = generate_patient_records(n_patients=n_patients, output_csv=str(raw_path))
    cleaned_df = preprocess_and_engineer(raw_df)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(processed_path, index=False)

    evaluations, scored_df = train_and_evaluate_models(cleaned_df)
    survival_df = stratified_survival_curves(scored_df)

    tableau_dir.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(tableau_dir / "patient_risk_dashboard.csv", index=False)
    survival_df.to_csv(tableau_dir / "survival_curves.csv", index=False)

    save_visualizations(evaluations, scored_df, survival_df, charts_dir)

    print("\nRisk Tier Distribution:")
    print(scored_df["risk_tier"].value_counts())
    print(f"\nTableau exports saved to: {tableau_dir}")
    print(f"Charts saved to: {charts_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Healthcare Analytics and Predictive Risk Stratification"
    )
    parser.add_argument("--patients", type=int, default=1000, help="Number of synthetic patients")
    args = parser.parse_args()
    run_pipeline(n_patients=args.patients)


if __name__ == "__main__":
    main()
