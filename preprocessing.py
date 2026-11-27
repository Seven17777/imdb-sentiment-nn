"""Identical text cleaning for data selection, training and inference."""
import html
import re


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(text))).strip()
