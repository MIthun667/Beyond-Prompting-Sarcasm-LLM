from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def retained_metrics(df: pd.DataFrame, score_col: str, lower_is_better: bool = True) -> pd.DataFrame:
    work = df.sort_values(score_col, ascending=lower_is_better).reset_index(drop=True)
    rows = []
    n = len(work)
    for keep in np.linspace(0.1, 1.0, 10):
        retain_n = max(1, int(round(keep * n)))
        retained = work.iloc[:retain_n]
        risk = float((retained["pred_label"] != retained["label"]).mean())
        selective_accuracy = float((retained["pred_label"] == retained["label"]).mean())
        macro_f1 = float(f1_score(retained["label"], retained["pred_label"], average="macro", zero_division=0))
        rows.append(
            {
                "coverage": retain_n / n,
                "risk": risk,
                "selective_accuracy": selective_accuracy,
                "retained_macro_f1": macro_f1,
            }
        )
    return pd.DataFrame(rows)


def aurc(curve_df: pd.DataFrame) -> float:
    curve_df = curve_df.sort_values("coverage")
    return float(np.trapz(curve_df["risk"], curve_df["coverage"]))

