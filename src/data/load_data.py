from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset

from src.utils.io import ensure_dir, write_json


TEXT_CANDIDATES = ["tweet", "text", "sentence", "content", "utterance"]
LABEL_CANDIDATES = ["sarcasm", "label", "irony", "class", "sarcastic"]
DIALECT_CANDIDATES = ["dialect", "variety", "region"]
SENTIMENT_CANDIDATES = ["sentiment", "polarity"]


@dataclass
class DatasetBundle:
    name: str
    dataset: DatasetDict
    schema: dict[str, Any]
    text_col: str
    label_col: str
    dialect_col: str | None
    sentiment_col: str | None


def _pick_column(columns: list[str], candidates: list[str]) -> str | None:
    lowered = {col.lower(): col for col in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    for candidate in candidates:
        for col in columns:
            if candidate in col.lower():
                return col
    return None


def _schema_for_dataset(ds: DatasetDict) -> dict[str, Any]:
    schema: dict[str, Any] = {}
    for split, split_ds in ds.items():
        schema[split] = {name: str(feature) for name, feature in split_ds.features.items()}
    return schema


def load_hf_dataset(name: str, cache_dir: str = "data/cache") -> DatasetBundle:
    ds = load_dataset(name, cache_dir=cache_dir)
    if isinstance(ds, Dataset):
        ds = DatasetDict({"train": ds})
    columns = list(next(iter(ds.values())).column_names)
    text_col = _pick_column(columns, TEXT_CANDIDATES)
    label_col = _pick_column(columns, LABEL_CANDIDATES)
    if text_col is None or label_col is None:
        raise ValueError(f"Could not infer text/label columns for dataset {name}. Columns: {columns}")
    dialect_col = _pick_column(columns, DIALECT_CANDIDATES)
    sentiment_col = _pick_column(columns, SENTIMENT_CANDIDATES)
    return DatasetBundle(
        name=name.split("/")[-1],
        dataset=ds,
        schema=_schema_for_dataset(ds),
        text_col=text_col,
        label_col=label_col,
        dialect_col=dialect_col,
        sentiment_col=sentiment_col,
    )


def standardize_dataset(bundle: DatasetBundle, output_dir: str = "data/processed") -> DatasetDict:
    ensure_dir(output_dir)
    standardized = {}
    for split, split_ds in bundle.dataset.items():
        df = split_ds.to_pandas()
        out = pd.DataFrame()
        out["text"] = df[bundle.text_col].astype(str)
        out["label_raw"] = df[bundle.label_col]
        out["label"] = df[bundle.label_col].map(normalize_binary_label)
        out["dialect"] = df[bundle.dialect_col].astype(str) if bundle.dialect_col and bundle.dialect_col in df else "unknown"
        out["sentiment"] = df[bundle.sentiment_col].astype(str) if bundle.sentiment_col and bundle.sentiment_col in df else "unknown"
        out["source_dataset"] = bundle.name
        standardized[split] = Dataset.from_pandas(out, preserve_index=False)
    write_json(
        {
            "dataset": bundle.name,
            "schema": bundle.schema,
            "text_col": bundle.text_col,
            "label_col": bundle.label_col,
            "dialect_col": bundle.dialect_col,
            "sentiment_col": bundle.sentiment_col,
        },
        Path(output_dir) / f"{bundle.name}_schema.json",
    )
    return DatasetDict(standardized)


def normalize_binary_label(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value > 0)
    text = str(value).strip().lower()
    positive = {"1", "sarcastic", "sarcasm", "ironic", "irony", "yes", "true", "positive"}
    negative = {"0", "non-sarcastic", "not_sarcastic", "not sarcastic", "no", "false", "negative"}
    if text in positive:
        return 1
    if text in negative:
        return 0
    return int(any(token in text for token in ["sar", "iron"]))

