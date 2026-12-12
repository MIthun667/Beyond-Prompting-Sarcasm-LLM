from __future__ import annotations

from datasets import Dataset, DatasetDict


def ensure_train_val_test(ds: DatasetDict, seed: int = 42, val_size: float = 0.1, test_size: float = 0.1) -> DatasetDict:
    if {"train", "validation", "test"}.issubset(set(ds.keys())):
        return ds
    if "train" not in ds:
        first_split = next(iter(ds.keys()))
        ds = DatasetDict({"train": ds[first_split]})
    train = ds["train"]
    split_once = train.train_test_split(test_size=test_size, seed=seed)
    split_twice = split_once["train"].train_test_split(test_size=val_size / max(1e-8, 1.0 - test_size), seed=seed)
    return DatasetDict(
        {
            "train": split_twice["train"],
            "validation": split_twice["test"],
            "test": split_once["test"],
        }
    )


def to_datasetdict(train: Dataset, validation: Dataset, test: Dataset) -> DatasetDict:
    return DatasetDict({"train": train, "validation": validation, "test": test})

