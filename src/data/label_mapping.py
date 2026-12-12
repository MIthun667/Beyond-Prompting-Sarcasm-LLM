from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LabelMapping:
    source_dataset: str
    target_dataset: str
    positive_label_name: str = "sarcastic"
    negative_label_name: str = "not_sarcastic"

    def to_binary(self, value: int | str) -> int:
        if isinstance(value, int):
            return int(value > 0)
        text = str(value).strip().lower()
        if text in {"sarcastic", "sarcasm", "ironic", "irony", "1"}:
            return 1
        return 0


def default_mapping(source_dataset: str, target_dataset: str) -> LabelMapping:
    return LabelMapping(source_dataset=source_dataset, target_dataset=target_dataset)

