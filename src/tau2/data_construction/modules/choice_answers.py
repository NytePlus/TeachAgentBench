"""Normalize source-bank answers to one unambiguous choice key."""

from __future__ import annotations

import re
from typing import Any


def _strip_math_markup(value: Any) -> str:
    text = str(value or "").strip()
    if len(text) >= 2 and text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    text = text.replace(r"\(", "").replace(r"\)", "").strip()
    if len(text) >= 2 and (text[0], text[-1]) in {("(", ")"), ("（", "）")}:
        text = text[1:-1].strip()
    return text


def _normalized_expression(value: Any) -> str:
    text = _strip_math_markup(value)
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = re.sub(r"^[A-Za-z]+\s*\\in\s*", "", text)
    return re.sub(r"\s+", "", text)


def single_correct_choice(
    answer: Any, options: list[dict[str, Any]] | dict[str, Any]
) -> str | None:
    """Return one choice key when the source answer maps unambiguously to it."""
    if isinstance(options, dict):
        choices = {str(key): str(value) for key, value in options.items()}
    else:
        choices = {
            str(item["key"]): str(item["content"])
            for item in options or []
            if item.get("key") and item.get("content") is not None
        }
    if not choices:
        return None
    label = _strip_math_markup(answer)
    if label in choices:
        return label
    normalized_answer = _normalized_expression(answer)
    matches = [
        key
        for key, content in choices.items()
        if _normalized_expression(content) == normalized_answer
    ]
    return matches[0] if len(matches) == 1 else None
