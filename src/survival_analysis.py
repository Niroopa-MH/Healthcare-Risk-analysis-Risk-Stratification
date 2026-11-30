"""Kaplan-Meier survival analysis stratified by predicted risk tier."""

import numpy as np
import pandas as pd


def compute_kaplan_meier(
    durations: np.ndarray, events: np.ndarray
) -> pd.DataFrame:
    """Compute Kaplan-Meier survival curve for given follow-up times and event flags."""
    order = np.argsort(durations)
    sorted_t = durations[order]
    sorted_e = events[order]

    unique_event_times = np.unique(sorted_t[sorted_e == 1])
    n_total = len(sorted_t)

    times = [0.0]
    survival_probs = [1.0]
    current_s = 1.0

    for t in unique_event_times:
        at_risk = int(np.sum(sorted_t >= t))
        d_i = int(np.sum((sorted_t == t) & (sorted_e == 1)))
        if at_risk > 0:
            current_s *= 1.0 - (d_i / at_risk)
            times.append(float(t))
            survival_probs.append(float(current_s))

    return pd.DataFrame({"time_days": times, "survival_probability": survival_probs})


def stratified_survival_curves(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Kaplan-Meier survival curves for each risk tier ('Low', 'Medium', 'High')."""
    curves = []
    for tier in ("Low", "Medium", "High"):
        sub = df[df["risk_tier"] == tier]
        if sub.empty:
            continue
        km = compute_kaplan_meier(
            sub["followup_days"].to_numpy(), sub["adverse_event"].to_numpy()
        )
        km["risk_tier"] = tier
        curves.append(km)

    return pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
