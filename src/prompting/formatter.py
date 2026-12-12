from __future__ import annotations

from typing import Any


def to_chat_messages(prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are a careful, JSON-compliant Arabic NLP research assistant."},
        {"role": "user", "content": prompt},
    ]


def format_instruction(text: str, label: int | None = None) -> str:
    prompt = (
        "Classify the Arabic text as SARCASTIC or NOT_SARCASTIC. "
        "Return JSON with sarcasm_label and confidence_score.\n\n"
        f"Text: {text}"
    )
    if label is not None:
        gold = "SARCASTIC" if label == 1 else "NOT_SARCASTIC"
        prompt += f"\nExpected label: {gold}"
    return prompt

