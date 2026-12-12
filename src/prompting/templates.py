from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


PROMPT_FILES = {
    "zero_shot": "prompts/zero_shot.txt",
    "few_shot": "prompts/few_shot.txt",
    "cot_zero_shot": "prompts/cot_zero_shot.txt",
    "cot_few_shot": "prompts/cot_few_shot.txt",
    "structured": "prompts/structured_prompt.txt",
    "dialect_aware": "prompts/dialect_aware_prompt.txt",
    "emoji_sensitive": "prompts/emoji_sensitive_prompt.txt",
}


def load_prompt_template(mode: str) -> str:
    path = PROMPT_FILES[mode]
    return Path(path).read_text(encoding="utf-8")


def build_few_shot_examples(df: pd.DataFrame, k: int = 4) -> str:
    rows = df.head(k).to_dict(orient="records")
    parts = []
    for row in rows:
        label = "SARCASTIC" if int(row["label"]) == 1 else "NOT_SARCASTIC"
        parts.append(f'Text: {row["text"]}\nLabel: {label}')
    return "\n\n".join(parts)


def render_prompt(
    mode: str,
    text: str,
    few_shot_df: pd.DataFrame | None = None,
    dialect_hint: str = "unknown",
    emoji_hint: str = "none",
) -> str:
    template = load_prompt_template(mode)
    few_shot_examples = build_few_shot_examples(few_shot_df) if few_shot_df is not None else ""
    return template.format(
        text=text,
        few_shot_examples=few_shot_examples,
        dialect_hint=dialect_hint,
        emoji_hint=emoji_hint,
    )


def export_prompt_templates(output_path: str = "outputs/appendix/prompt_templates.md") -> None:
    lines = ["# Prompt Templates", ""]
    for mode, path in PROMPT_FILES.items():
        lines.append(f"## {mode}")
        lines.append("")
        lines.append("```text")
        lines.append(Path(path).read_text(encoding="utf-8").rstrip())
        lines.append("```")
        lines.append("")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")

