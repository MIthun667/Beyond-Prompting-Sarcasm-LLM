from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError

from src.utils.io import ensure_dir, write_csv


TABLE_FILES = {
    "main_results": "outputs/tables/main_results.csv",
    "ablation_results": "outputs/tables/ablation_results.csv",
    "calibration_results": "outputs/tables/calibration_results.csv",
    "cross_dataset_results": "outputs/tables/cross_dataset_results.csv",
    "selective_prediction_results": "outputs/tables/selective_prediction_results.csv",
    "prompt_comparison_results": "outputs/tables/prompt_comparison_results.csv",
    "emoji_analysis_results": "outputs/tables/emoji_analysis_results.csv",
    "dialect_analysis_results": "outputs/tables/dialect_analysis_results.csv",
}


TABLE_SCHEMAS = {
    "main_results": ["model_name", "prompt_type", "dataset", "accuracy", "precision", "recall", "f1_macro", "f1_weighted", "f1_sarcastic", "auroc", "ece", "brier", "aurc"],
    "ablation_results": ["dataset", "ablation", "setting", "accuracy", "macro_f1", "weighted_f1"],
    "calibration_results": ["dataset", "split", "prompt_mode", "ece", "brier", "nll"],
    "cross_dataset_results": ["transfer", "source_dataset", "target_dataset", "prompt_mode", "accuracy", "macro_f1", "weighted_f1"],
    "selective_prediction_results": ["coverage", "risk", "selective_accuracy", "retained_macro_f1", "aurc"],
    "prompt_comparison_results": ["model_name", "prompt_type", "dataset", "accuracy", "precision", "recall", "f1_macro", "f1_weighted", "f1_sarcastic", "auroc", "ece", "brier", "aurc"],
    "emoji_analysis_results": ["dataset", "emoji_setting", "has_emoji", "accuracy", "macro_f1", "weighted_f1"],
    "dialect_analysis_results": ["dataset", "dialect", "accuracy", "macro_f1", "weighted_f1"],
}


def save_named_table(name: str, df: pd.DataFrame) -> None:
    path = Path(TABLE_FILES[name])
    ensure_dir(path.parent)
    schema = TABLE_SCHEMAS[name]
    for column in schema:
        if column not in df.columns:
            df[column] = pd.NA
    df = df[schema]
    if path.exists() and path.stat().st_size > 0:
        try:
            existing = pd.read_csv(path)
        except EmptyDataError:
            existing = pd.DataFrame(columns=schema)
        for column in schema:
            if column not in existing.columns:
                existing[column] = pd.NA
        existing = existing[schema]
        merged = pd.concat([existing, df], ignore_index=True)
        write_csv(merged, path)
    else:
        write_csv(df, path)


def initialize_result_tables() -> None:
    ensure_dir("outputs/tables")
    for name, path in TABLE_FILES.items():
        target = Path(path)
        if not target.exists():
            pd.DataFrame(columns=TABLE_SCHEMAS[name]).to_csv(target, index=False)
        else:
            try:
                existing = pd.read_csv(target)
            except EmptyDataError:
                existing = pd.DataFrame(columns=TABLE_SCHEMAS[name])
            for column in TABLE_SCHEMAS[name]:
                if column not in existing.columns:
                    existing[column] = pd.NA
            existing = existing[TABLE_SCHEMAS[name]]
            existing.to_csv(target, index=False)
