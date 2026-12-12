from __future__ import annotations

import json
import re
from typing import Any


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def safe_parse_model_output(text: str) -> dict[str, Any]:
    text = text.strip()
    match = JSON_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            return postprocess_prediction(parsed, raw_text=text)
        except json.JSONDecodeError:
            pass
    return postprocess_prediction(heuristic_parse(text), raw_text=text)


def heuristic_parse(text: str) -> dict[str, Any]:
    lowered = text.lower()
    sarcastic = "sarcastic" in lowered or "sarcasm" in lowered or '"1"' in lowered
    not_sarcastic = "not_sarcastic" in lowered or "not sarcastic" in lowered
    if not_sarcastic:
        label = 0
    else:
        label = 1 if sarcastic else 0
    confidence = _find_float(text)
    return {
        "sarcasm_label": "SARCASTIC" if label == 1 else "NOT_SARCASTIC",
        "confidence_score": confidence,
        "rationale": text[:500],
    }


def _find_float(text: str) -> float:
    match = re.search(r"([01](?:\.\d+)?)", text)
    if match:
        value = float(match.group(1))
        if 0.0 <= value <= 1.0:
            return value
    return 0.5


def postprocess_prediction(parsed: dict[str, Any], raw_text: str) -> dict[str, Any]:
    label_text = str(parsed.get("sarcasm_label", parsed.get("label", "NOT_SARCASTIC"))).upper()
    label = 1 if "SAR" in label_text or label_text == "1" else 0
    confidence = parsed.get("confidence_score", parsed.get("confidence", 0.5))
    try:
        confidence = float(confidence)
    except Exception:
        confidence = 0.5
    confidence = min(max(confidence, 0.0), 1.0)
    parsed["pred_label"] = label
    parsed["sarcasm_label"] = "SARCASTIC" if label == 1 else "NOT_SARCASTIC"
    parsed["confidence_score"] = confidence
    parsed["raw_output"] = raw_text
    return parsed

