# Adapted from CinderD/TeachArena d9a673dc (CC BY 4.0); see NOTICE.md.
"""Utilities for repairing common malformed JSON emitted by LLM judges."""

from __future__ import annotations


def escape_invalid_json_backslashes(text: str) -> str:
    """Double invalid JSON backslashes while preserving valid escape sequences."""
    if not text:
        return text

    valid_simple_escapes = {'"', "\\", "/", "b", "f", "n", "r", "t"}
    out: list[str] = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue

        if i + 1 >= n:
            out.append("\\\\")
            i += 1
            continue

        nxt = text[i + 1]
        if nxt in valid_simple_escapes:
            out.append("\\")
            out.append(nxt)
            i += 2
            continue

        if nxt == "u" and i + 5 < n:
            hex_digits = text[i + 2 : i + 6]
            if len(hex_digits) == 4 and all(
                c in "0123456789abcdefABCDEF" for c in hex_digits
            ):
                out.append("\\u")
                out.append(hex_digits)
                i += 6
                continue

        out.append("\\\\")
        i += 1

    return "".join(out)
