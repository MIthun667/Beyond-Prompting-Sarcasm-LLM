from __future__ import annotations

import re
from typing import Literal

import emoji
import pandas as pd


ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
USER_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
MULTISPACE_RE = re.compile(r"\s+")


def clean_arabic_text(
    text: str,
    normalize_urls: bool = True,
    normalize_users: bool = True,
    normalize_hashtags: bool = False,
) -> str:
    text = str(text)
    if normalize_urls:
        text = URL_RE.sub("<URL>", text)
    if normalize_users:
        text = USER_RE.sub("<USER>", text)
    if normalize_hashtags:
        text = HASHTAG_RE.sub(r"\1", text)
    text = ARABIC_DIACRITICS.sub("", text)
    text = text.replace("\u0640", "")
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def transform_emojis(text: str, mode: Literal["preserve", "remove", "describe"]) -> str:
    if mode == "preserve":
        return text
    if mode == "remove":
        return emoji.replace_emoji(text, replace="")
    if mode == "describe":
        return emoji.demojize(text, delimiters=(" <", "> "))
    raise ValueError(f"Unsupported emoji mode: {mode}")


def extract_emoji_hint(text: str) -> str:
    descriptions = []
    for char in text:
        if emoji.is_emoji(char):
            descriptions.append(emoji.demojize(char))
    return ", ".join(descriptions) if descriptions else "none"


def preprocess_frame(df: pd.DataFrame, emoji_mode: Literal["preserve", "remove", "describe"]) -> pd.DataFrame:
    out = df.copy()
    out["text_original"] = out["text"].astype(str)
    out["emoji_hint"] = out["text_original"].map(extract_emoji_hint)
    out["text"] = out["text_original"].map(clean_arabic_text).map(lambda x: transform_emojis(x, emoji_mode))
    out["has_emoji"] = out["emoji_hint"].ne("none").astype(int)
    out["text_length"] = out["text"].str.len()
    return out

