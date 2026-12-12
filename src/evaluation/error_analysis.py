from __future__ import annotations

import pandas as pd


def collect_error_slices(df: pd.DataFrame) -> dict[str, list[dict]]:
    wrong = df[df["pred_label"] != df["label"]].copy()
    fp = wrong[(wrong["pred_label"] == 1) & (wrong["label"] == 0)]
    fn = wrong[(wrong["pred_label"] == 0) & (wrong["label"] == 1)]
    high_conf_wrong = wrong.sort_values("confidence_score", ascending=False).head(25)
    high_uncertainty = df.sort_values("entropy", ascending=False).head(25) if "entropy" in df else df.head(0)
    dialect_fail = wrong[wrong["dialect"].astype(str).str.lower().ne("unknown")].head(25)
    emoji_fail = wrong[wrong["has_emoji"] == 1].head(25) if "has_emoji" in df else wrong.head(0)
    return {
        "false_positives": fp.to_dict(orient="records"),
        "false_negatives": fn.to_dict(orient="records"),
        "high_confidence_wrong": high_conf_wrong.to_dict(orient="records"),
        "high_uncertainty_cases": high_uncertainty.to_dict(orient="records"),
        "dialect_specific_failures": dialect_fail.to_dict(orient="records"),
        "emoji_specific_failures": emoji_fail.to_dict(orient="records"),
    }

