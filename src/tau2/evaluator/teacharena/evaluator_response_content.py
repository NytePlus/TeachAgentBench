# Adapted from CinderD/TeachArena d9a673dc (CC BY 4.0); see NOTICE.md.
"""
Response Content Evaluator — programmatic verification of agent response content.

For tasks (especially Stage 1 EI) where the agent's text response contains
verifiable facts, numbers, or classifications. Checks are purely programmatic
(regex/keyword matching), no LLM judge involved.

Each task can define `response_checks` in evaluation_criteria:
  [
    {"type": "contains", "value": "chain_rule", "case_insensitive": true},
    {"type": "contains_number", "value": 0.42, "tolerance": 0.05, "context": "hake.*gain|class.*average"},
    {"type": "contains_any", "values": ["base rate neglect", "ignoring prior", "neglecting base rates"]},
    {"type": "not_contains", "value": "62.5%"},
    {"type": "student_ranked_before", "first": "stu_di", "second": "stu_mn"},
  ]
"""

import re
import unicodedata
from typing import Optional

from tau2.data_model.message import Message

PEDAGOGICAL_JUDGMENT_RESPONSE_WEIGHT = 0.55
PEDAGOGICAL_JUDGMENT_NL_WEIGHT = 0.45


def _get_last_assistant_text(trajectory: list[Message]) -> str:
    """Extract all assistant message text from the trajectory."""
    parts = []
    for msg in trajectory:
        if msg.role == "assistant" and msg.content:
            parts.append(msg.content)
    return "\n".join(parts)


_TEXT_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00d7": "x",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
)


def _normalize_text(text: str, case_insensitive: bool = True) -> str:
    """Normalize formatting without changing semantic content."""
    normalized = unicodedata.normalize("NFKC", text).translate(_TEXT_TRANSLATION)
    if case_insensitive:
        normalized = normalized.lower()
    return normalized


def _tokenize_for_match(text: str, case_insensitive: bool = True) -> list[str]:
    normalized = _normalize_text(text, case_insensitive)
    return re.findall(r"[a-z0-9]+", normalized)


def _token_variants(token: str) -> set[str]:
    variants = {token}
    if len(token) > 4 and token.endswith("ies"):
        variants.add(token[:-3] + "y")
    if len(token) > 4 and token.endswith("ing"):
        variants.add(token[:-3])
        variants.add(token[:-3] + "e")
    if len(token) > 3 and token.endswith("ed"):
        variants.add(token[:-2])
        variants.add(token[:-2] + "e")
    if len(token) > 3 and token.endswith("es"):
        variants.add(token[:-2])
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        variants.add(token[:-1])
    return {variant for variant in variants if variant}


def _tokens_equivalent(actual: str, expected: str) -> bool:
    return bool(_token_variants(actual) & _token_variants(expected))


def _ordered_tokens_match(
    text_tokens: list[str],
    value_tokens: list[str],
    max_gap: int = 3,
) -> bool:
    """Match expected tokens in order, allowing small wording/punctuation gaps."""
    if not value_tokens:
        return False

    start_positions = [
        index
        for index, token in enumerate(text_tokens)
        if _tokens_equivalent(token, value_tokens[0])
    ]
    for start in start_positions:
        text_index = start + 1
        previous_index = start
        matched = True
        for expected in value_tokens[1:]:
            found_index = -1
            search_end = min(len(text_tokens), previous_index + max_gap + 2)
            for candidate_index in range(text_index, search_end):
                if _tokens_equivalent(text_tokens[candidate_index], expected):
                    found_index = candidate_index
                    break
            if found_index < 0:
                matched = False
                break
            previous_index = found_index
            text_index = found_index + 1
        if matched:
            return True
    return False


def _phrase_in_text(text: str, value: str, case_insensitive: bool = True) -> bool:
    """Robust deterministic phrase check for response_checks.

    The first two checks preserve exact substring semantics after light Unicode
    normalization. The token fallback catches formatting-only variants such as
    backticked identifiers, smart punctuation, hyphenation, and simple
    singular/plural or inflection differences without invoking an LLM judge.
    """
    normalized_text = _normalize_text(text, case_insensitive)
    normalized_value = _normalize_text(value, case_insensitive)
    if normalized_value in normalized_text:
        return True

    text_tokens = _tokenize_for_match(text, case_insensitive)
    value_tokens = _tokenize_for_match(value, case_insensitive)
    return _ordered_tokens_match(text_tokens, value_tokens)


def _check_contains(text: str, value: str, case_insensitive: bool = True) -> bool:
    return _phrase_in_text(text, value, case_insensitive)


def _check_contains_number(
    text: str, value: float, tolerance: float = 0.05, context: Optional[str] = None
) -> bool:
    """Check if text contains a number close to `value` within tolerance.
    If context is given, only search within text matching the context regex."""
    search_text = text
    if context:
        # Find all passages matching context pattern
        matches = re.findall(f"(?si)(?:.{{0,200}})(?:{context})(?:.{{0,200}})", text)
        if matches:
            search_text = " ".join(matches)
        else:
            search_text = text  # fallback to full text

    # Extract all numbers (int and float)
    search_text = _normalize_text(search_text, case_insensitive=False)
    numbers = re.findall(r"-?\d+\.?\d*", search_text)
    for n_str in numbers:
        try:
            n = float(n_str)
            if abs(n - value) <= tolerance:
                return True
            # Also check percentage form: 0.42 ↔ 42%
            if abs(n / 100 - value) <= tolerance:
                return True
            if abs(n - value * 100) <= tolerance:
                return True
        except ValueError:
            continue
    return False


def _check_contains_any(
    text: str, values: list[str], case_insensitive: bool = True
) -> bool:
    return any(_phrase_in_text(text, value, case_insensitive) for value in values)


def _contains_any_matches(
    text: str, values: list[str], case_insensitive: bool = True
) -> list[str]:
    return [value for value in values if _phrase_in_text(text, value, case_insensitive)]


def _check_not_contains(text: str, value: str, case_insensitive: bool = True) -> bool:
    return not _phrase_in_text(text, value, case_insensitive)


def _check_student_ranked_before(text: str, first: str, second: str) -> bool:
    """Check that `first` student appears before `second` in the agent's ranking/discussion."""
    t = text.lower().replace("_", " ")
    first_norm = first.lower().replace("_", " ")
    second_norm = second.lower().replace("_", " ")
    pos_first = t.find(first_norm)
    pos_second = t.find(second_norm)
    if pos_first < 0 or pos_second < 0:
        return False
    return pos_first < pos_second


def aggregate_pedagogical_judgment_reward(
    *,
    nl_reward: float,
    response_check_reward: float,
) -> float:
    """Aggregate Stage-1 EI rewards without one minor check zeroing the task.

    Stage-1 EI tasks use RESPONSE_CHECK for deterministic ground-truth anchors
    and NL_ASSERTION for reasoning quality. A pure product made a single brittle
    substring or judge miss collapse an otherwise correct answer. We keep a hard
    floor for true collapses (either component is zero), then use a weighted
    average that still requires high performance on both components to pass
    under the release-candidate 0.90 threshold.
    """
    nl = max(0.0, min(1.0, float(nl_reward)))
    response = max(0.0, min(1.0, float(response_check_reward)))
    if nl == 0.0 or response == 0.0:
        return 0.0
    return (
        PEDAGOGICAL_JUDGMENT_NL_WEIGHT * nl
        + PEDAGOGICAL_JUDGMENT_RESPONSE_WEIGHT * response
    )


class ResponseContentEvaluator:
    """Programmatic response content verification for insight-first tasks."""

    @classmethod
    def calculate_reward(
        cls,
        task,
        full_trajectory: list[Message],
    ) -> dict:
        """
        Evaluate response content checks defined in task.evaluation_criteria.response_checks.

        Returns:
            dict with 'reward' (float), 'checks' (list of check results), 'info' (dict)
        """
        ec = task.evaluation_criteria
        if ec is None:
            return {"reward": 1.0, "checks": [], "info": {"note": "No response checks"}}

        checks = getattr(ec, "response_checks", None) or []
        if not checks:
            return {
                "reward": 1.0,
                "checks": [],
                "info": {"note": "No response checks defined"},
            }

        text = _get_last_assistant_text(full_trajectory)
        if not text:
            return {
                "reward": 0.0,
                "checks": [],
                "info": {"error": "No assistant response found"},
            }

        results = []
        for check in checks:
            check_type = check.get("type", "")
            met = False
            reason = ""

            if check_type == "contains":
                met = _check_contains(
                    text, check["value"], check.get("case_insensitive", True)
                )
                reason = (
                    f"'{check['value']}' {'found' if met else 'NOT found'} in response"
                )

            elif check_type == "contains_number":
                met = _check_contains_number(
                    text,
                    check["value"],
                    tolerance=check.get("tolerance", 0.05),
                    context=check.get("context"),
                )
                reason = f"Number ~{check['value']}±{check.get('tolerance', 0.05)} {'found' if met else 'NOT found'}"

            elif check_type == "contains_any":
                met = _check_contains_any(
                    text, check["values"], check.get("case_insensitive", True)
                )
                matched = _contains_any_matches(
                    text, check["values"], check.get("case_insensitive", True)
                )
                reason = (
                    f"Matched: {matched}" if met else f"None of {check['values']} found"
                )

            elif check_type == "not_contains":
                met = _check_not_contains(
                    text, check["value"], check.get("case_insensitive", True)
                )
                reason = (
                    f"'{check['value']}' correctly absent"
                    if met
                    else f"'{check['value']}' found (should not be)"
                )

            elif check_type == "student_ranked_before":
                met = _check_student_ranked_before(
                    text, check["first"], check["second"]
                )
                reason = f"{check['first']} {'before' if met else 'NOT before'} {check['second']}"

            results.append(
                {
                    "check": check,
                    "met": met,
                    "reason": reason,
                }
            )

        n_met = sum(1 for r in results if r["met"])
        total = len(results)
        reward = n_met / total if total > 0 else 1.0

        return {
            "reward": reward,
            "checks": results,
            "info": {
                "n_met": n_met,
                "total": total,
                "response_length": len(text),
            },
        }
