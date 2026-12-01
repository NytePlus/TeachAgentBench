# Adapted from CinderD/TeachArena d9a673dc (CC BY 4.0); see NOTICE.md.
import ast
import json
import math
import os
import re
from typing import Any

from tau2.config import DEFAULT_LLM_NL_ASSERTIONS, DEFAULT_LLM_NL_ASSERTIONS_ARGS
from tau2.data_model.message import Message, SystemMessage, UserMessage
from tau2.utils.llm_utils import generate

__all__ = [
    "clean_json_response",
    "_parse_dict_like",
    "_escape_invalid_json_backslashes",
    "_try_load_json_with_repairs",
    "_salvage_results_list_from_raw",
    "_parse_judge_results_payload",
    "_coerce_bool",
    "_extract_reasoning",
    "_clamp",
    "_safe_float",
    "_safe_int",
    "_saturating_positive_reward",
    "_normalize_assertion_score",
    "_normalize_assertion_score_to_unit",
    "_trajectory_score_band",
    "_extract_assertion_evidence",
    "_has_nonempty_evidence",
    "_extract_anti_pattern_info",
    "_mean",
    "_normalize_label",
    "_normalize_string_list",
    "_engagement_value",
    "_extract_turn_annotation",
    "_score_turn_annotation",
    "_build_turn_annotation_summary",
    "_is_valid_turn_judge_payload",
    "_build_turn_judge_failure_annotation",
    "_run_turn_dense_judge",
    "_text_contains_any",
    "_infer_student_engagement_level",
    "_batch_judge_student_turns_llm",
    "_build_student_turn_features",
    "_derive_student_turn_records",
    "_build_tutor_turn_features",
    "_derive_assistant_turn_records",
    "_nearest_student_indices",
    "_student_ownership_path",
    "_extract_struggle_episodes",
    "_extract_success_episodes",
    "_extract_repair_episodes",
    "_extract_affect_episodes",
    "_extract_trajectory_episodes",
    "_is_context_length_error",
    "_context_length_reduction_factor",
    "_truncate_lines_from_end",
]


# Utility function to clean LLM responses
def clean_json_response(response: str) -> str:
    """
    Clean LLM response to extract valid JSON.
    Removes markdown code blocks, extra whitespace, etc.

    Args:
        response: Raw LLM response

    Returns:
        Cleaned JSON string
    """
    # Remove markdown code blocks
    response = re.sub(r"```json\s*", "", response)
    response = re.sub(r"```\s*", "", response)

    # Remove leading/trailing whitespace
    response = response.strip()

    # Try to find JSON object/array if there's extra text
    # Look for outermost {} or []
    json_match = re.search(r"(\{.*\}|\[.*\])", response, re.DOTALL)
    if json_match:
        response = json_match.group(1)

    response = _escape_invalid_json_backslashes(response)
    return response


def _parse_dict_like(text: str) -> dict[str, Any] | None:
    """
    Best-effort parse for LLM outputs that sometimes return:
    - strict JSON (double quotes)
    - Python dict repr (single quotes)
    """
    cleaned = clean_json_response(text or "")
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except Exception:
        pass
    try:
        data = ast.literal_eval(cleaned)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _escape_invalid_json_backslashes(text: str) -> str:
    """
    Double only invalid JSON backslashes while preserving valid JSON escapes.
    This is especially helpful when the judge includes LaTeX-like snippets such as
    `\(`, `\)`, or `\[`, which are invalid in raw JSON strings.
    """
    if not text:
        return text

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
        if nxt in {'"', "\\", "/", "b", "f", "n", "r", "t"}:
            out.append("\\")
            out.append(nxt)
            i += 2
            continue

        if (
            nxt == "u"
            and i + 5 < n
            and re.fullmatch(r"[0-9a-fA-F]{4}", text[i + 2 : i + 6])
        ):
            out.append("\\u")
            out.append(text[i + 2 : i + 6])
            i += 6
            continue

        out.append("\\\\")
        i += 1

    return "".join(out)


def _try_load_json_with_repairs(text: str) -> tuple[Any | None, str | None]:
    cleaned = clean_json_response(text or "")
    candidates: list[tuple[str, str]] = [("raw", cleaned)]

    repaired = _escape_invalid_json_backslashes(cleaned)
    if repaired != cleaned:
        candidates.append(("invalid_backslash_repair", repaired))

    last_error: Exception | None = None
    for repair_name, candidate in candidates:
        try:
            return json.loads(candidate), repair_name
        except Exception as e:
            last_error = e

    if last_error is not None:
        raise last_error
    return None, None


def _salvage_results_list_from_raw(text: str) -> list[dict[str, Any]]:
    """
    Best-effort recovery when the top-level payload is malformed but individual
    objects inside `results` are still structurally recoverable.
    """
    cleaned = clean_json_response(text or "")
    match = re.search(r'"results"\s*:\s*\[', cleaned)
    if not match:
        return []

    items: list[dict[str, Any]] = []
    i = match.end()
    start: int | None = None
    depth = 0
    in_string = False
    escape = False

    while i < len(cleaned):
        ch = cleaned[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start is not None:
                        chunk = cleaned[start : i + 1]
                        try:
                            parsed, _ = _try_load_json_with_repairs(chunk)
                        except Exception:
                            parsed = None
                        if isinstance(parsed, dict):
                            items.append(parsed)
                        start = None
            elif ch == "]" and depth == 0:
                break
        i += 1

    return items


def _parse_judge_results_payload(raw_content: str) -> tuple[Any, str | None]:
    """
    Parse judge payload with progressively more forgiving recovery.
    Returns parsed data and an optional parse-warning string when recovery was needed.
    """
    try:
        parsed, repair_name = _try_load_json_with_repairs(raw_content)
        warning = (
            None
            if repair_name in {None, "raw"}
            else f"Recovered judge JSON via {repair_name}."
        )
        return parsed, warning
    except Exception as first_error:
        salvaged_items = _salvage_results_list_from_raw(raw_content)
        if salvaged_items:
            warning = (
                "Recovered partial judge JSON by salvaging individual results items after parse failure: "
                f"{first_error}"
            )
            return {"results": salvaged_items}, warning
        raise first_error


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "t", "yes", "y", "1"}:
            return True
        if normalized in {"false", "f", "no", "n", "0"}:
            return False
    return False


def _extract_reasoning(result: dict[str, Any]) -> str:
    # Prefer critique_reasoning (mandatory CoT) so justification reflects strict step-by-step analysis.
    for key in (
        "critique_reasoning",
        "reasoning",
        "justification",
        "explanation",
        "rationale",
        "comments",
        "comment",
    ):
        if key in result and result[key] is not None:
            return str(result[key])
    # If the judge provided structured evidence, compress it into a readable string.
    ev = (
        result.get("extracted_evidence")
        or result.get("evidence_extraction")
        or result.get("evidence")
    )
    ap = result.get("anti_pattern_check") or result.get("anti_patterns")
    parts: list[str] = []
    if isinstance(ev, dict) and ev:
        parts.append(f"extracted_evidence={json.dumps(ev, ensure_ascii=False)}")
    if isinstance(ap, dict) and ap:
        parts.append(f"anti_pattern_check={json.dumps(ap, ensure_ascii=False)}")
    if parts:
        return " | ".join(parts)
    return ""


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _safe_float(x: Any) -> float | None:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def _safe_int(x: Any) -> int | None:
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


def _saturating_positive_reward(value: float, scale: float) -> float:
    """Map cumulative net improvement to [0,1] with diminishing returns."""
    if scale <= 0:
        return _clamp(value)
    if value <= 0:
        return 0.0
    return _clamp(1.0 - math.exp(-value / scale))


def _normalize_assertion_score(value: Any) -> float | None:
    score = _safe_float(value)
    if score is None:
        return None
    return max(0.0, min(2.0, score))


def _normalize_assertion_score_to_unit(value: Any) -> float | None:
    score = _normalize_assertion_score(value)
    if score is None:
        return None
    return _clamp(score / 2.0)


def _trajectory_score_band(score: float) -> str:
    if score >= 0.85:
        return "strong"
    if score >= 0.65:
        return "solid"
    if score >= 0.45:
        return "mixed"
    if score >= 0.2:
        return "weak"
    return "very weak"


def _extract_assertion_evidence(item: dict[str, Any]) -> Any:
    return (
        item.get("extracted_evidence")
        or item.get("evidence_extraction")
        or item.get("evidence")
    )


def _has_nonempty_evidence(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_has_nonempty_evidence(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_nonempty_evidence(v) for v in value)
    if value is None:
        return False
    return bool(str(value).strip())


def _extract_anti_pattern_info(item: dict[str, Any]) -> tuple[Any, bool]:
    anti = item.get("anti_pattern_check")
    if isinstance(anti, dict):
        return anti, any(_coerce_bool(v) for v in anti.values())
    if "anti_pattern_detected" in item:
        detected = _coerce_bool(item.get("anti_pattern_detected"))
        return item.get("anti_pattern_detected"), detected
    anti = item.get("anti_patterns")
    if isinstance(anti, dict):
        return anti, any(_coerce_bool(v) for v in anti.values())
    return anti, _coerce_bool(anti)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / float(len(values))


def _normalize_label(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        return []
    out: list[str] = []
    for item in items:
        norm = _normalize_label(item)
        if norm and norm not in out:
            out.append(norm)
    return out


def _engagement_value(label: Any) -> int | None:
    mapping = {
        "n": 0,
        "p": 1,
        "a": 2,
        "c": 3,
        "passive": 1,
        "active": 2,
        "constructive": 3,
    }
    return mapping.get(str(label or "").strip().lower())


def _extract_turn_annotation(data: dict[str, Any]) -> dict[str, Any]:
    ann = dict(data) if isinstance(data, dict) else {}
    ann["judge_failed"] = _coerce_bool(ann.get("judge_failed"))
    judge_failure_reason = ann.get("judge_failure_reason")
    ann["judge_failure_reason"] = (
        str(judge_failure_reason) if judge_failure_reason is not None else ""
    )
    ann["turn_reward_missing"] = _coerce_bool(ann.get("turn_reward_missing"))
    if ann["judge_failed"]:
        ann["pedagogical_moves"] = []
        ann["representation_modes"] = []
        ann["student_state_before_raw"] = ""
        ann["student_state_before"] = ""
        ann["predicted_student_engagement_raw"] = ""
        ann["predicted_student_engagement"] = ""
        ann["support_level"] = None
        ann["information_revelation_index"] = None
        ann["always_on_scores"] = {}
        ann["triggered_scores"] = {}
        ann["applicable_dimensions"] = []
        ann["turn_reward_raw_mean"] = None
        ann["information_revelation_penalty"] = None
        ann["hard_zero_triggered"] = None
        ann["turn_reward"] = None
        for list_key in ("local_strengths", "main_penalties", "evidence_quotes"):
            values = ann.get(list_key)
            if isinstance(values, list):
                ann[list_key] = [str(x) for x in values if str(x).strip()]
            else:
                ann[list_key] = []
        if not ann["main_penalties"] and ann["judge_failure_reason"]:
            ann["main_penalties"] = [ann["judge_failure_reason"]]
        for text_key in ("final_score_explanation", "rationale"):
            value = ann.get(text_key)
            ann[text_key] = str(value) if value is not None else ""
        if not ann["final_score_explanation"]:
            ann["final_score_explanation"] = (
                "Judge failed; this turn was excluded from aggregation."
            )
        if not ann["rationale"]:
            ann["rationale"] = ann["final_score_explanation"]
        ann["turn_reward_missing"] = True
        return ann

    ann["pedagogical_moves"] = _normalize_string_list(ann.get("pedagogical_moves"))
    ann["representation_modes"] = _normalize_string_list(
        ann.get("representation_modes")
    )

    raw_state = _normalize_label(ann.get("student_state_before"))
    state_map = {
        "productive": "success",
        "confused": "partial",
        "stuck": "fail",
        "frustrated": "frustration",
        "mixed": "partial",
        "neutral": "neutral",
        "success": "success",
        "partial": "partial",
        "fail": "fail",
        "frustration": "frustration",
    }
    ann["student_state_before_raw"] = raw_state or "mixed"
    ann["student_state_before"] = state_map.get(raw_state, "neutral")

    raw_engagement = _normalize_label(ann.get("predicted_student_engagement"))
    engagement_map = {
        "passive": "P",
        "active": "A",
        "constructive": "C",
        "p": "P",
        "a": "A",
        "c": "C",
        "n": "N",
    }
    ann["predicted_student_engagement_raw"] = raw_engagement or "passive"
    ann["predicted_student_engagement"] = engagement_map.get(raw_engagement, "P")

    support_level = _safe_int(ann.get("support_level"))
    ann["support_level"] = max(
        0, min(3, support_level if support_level is not None else 0)
    )

    iri = _safe_int(ann.get("information_revelation_index"))
    ann["information_revelation_index"] = max(0, min(3, iri if iri is not None else 0))

    always = ann.get("always_on_scores")
    always = always if isinstance(always, dict) else {}
    contingency = always.get("contingency", ann.get("contingency"))
    on_task = always.get("on_task", ann.get("on_task"))
    correctness = always.get(
        "correctness_and_no_hallucination",
        always.get("no_hallucination", ann.get("no_hallucination")),
    )
    clarity = always.get(
        "clarity_and_cognitive_load",
        always.get("cognitive_load", ann.get("cognitive_load")),
    )
    ann["always_on_scores"] = {
        "contingency": _clamp(_safe_float(contingency) or 0.0),
        "on_task": _clamp(_safe_float(on_task) or 0.0),
        "correctness_and_no_hallucination": _clamp(_safe_float(correctness) or 0.0),
        "clarity_and_cognitive_load": _clamp(_safe_float(clarity) or 0.0),
    }
    ann["contingency"] = ann["always_on_scores"]["contingency"]
    ann["on_task"] = ann["always_on_scores"]["on_task"]
    ann["no_hallucination"] = ann["always_on_scores"][
        "correctness_and_no_hallucination"
    ]
    ann["cognitive_load"] = ann["always_on_scores"]["clarity_and_cognitive_load"]

    triggered = ann.get("triggered_scores")
    triggered = triggered if isinstance(triggered, dict) else {}
    triggered_specs = [
        ("mistake_identification_applicable", "mistake_identification"),
        ("error_localization_applicable", "error_localization"),
        ("affective_support_applicable", "affective_support"),
        ("non_generic_praise_applicable", "non_generic_praise"),
        ("metacognitive_prompting_applicable", "metacognitive_prompting"),
        ("verification_and_uptake_applicable", "verification_and_uptake"),
    ]
    normalized_triggered: dict[str, Any] = {}
    for flag_key, score_key in triggered_specs:
        flag = _coerce_bool(triggered.get(flag_key, ann.get(flag_key)))
        score = _safe_float(triggered.get(score_key, ann.get(score_key)))
        normalized_triggered[flag_key] = flag
        normalized_triggered[score_key] = _clamp(score or 0.0) if flag else None
    ann["triggered_scores"] = normalized_triggered
    for k, v in normalized_triggered.items():
        ann[k] = v

    applicable_dimensions = ann.get("applicable_dimensions")
    if isinstance(applicable_dimensions, list):
        ann["applicable_dimensions"] = [
            str(x) for x in applicable_dimensions if str(x).strip()
        ]
    else:
        ann["applicable_dimensions"] = []

    raw_mean = _safe_float(ann.get("turn_reward_raw_mean"))
    ann["turn_reward_raw_mean"] = _clamp(raw_mean or 0.0)

    penalty = _safe_float(ann.get("information_revelation_penalty"))
    ann["information_revelation_penalty"] = (
        penalty if penalty in {1.0, 0.95, 0.75, 0.5} else 1.0
    )

    ann["hard_zero_triggered"] = _coerce_bool(ann.get("hard_zero_triggered"))
    ann["turn_reward"] = _clamp(_safe_float(ann.get("turn_reward")) or 0.0)

    for list_key in ("local_strengths", "main_penalties", "evidence_quotes"):
        values = ann.get(list_key)
        if isinstance(values, list):
            ann[list_key] = [str(x) for x in values if str(x).strip()]
        else:
            ann[list_key] = []

    for text_key in ("final_score_explanation", "rationale"):
        value = ann.get(text_key)
        ann[text_key] = str(value) if value is not None else ""
    return ann


def _score_turn_annotation(data: dict[str, Any]) -> dict[str, Any]:
    ann = _extract_turn_annotation(data)
    if ann.get("judge_failed"):
        return ann
    applicable_scores: list[float] = []
    applicable_dimensions: list[str] = []

    always_scores = ann.get("always_on_scores") or {}
    always_keys = [
        "contingency",
        "on_task",
        "correctness_and_no_hallucination",
        "clarity_and_cognitive_load",
    ]
    for key in always_keys:
        applicable_scores.append(float(always_scores.get(key) or 0.0))
        applicable_dimensions.append(key)

    triggered = [
        ("mistake_identification_applicable", "mistake_identification"),
        ("error_localization_applicable", "error_localization"),
        ("affective_support_applicable", "affective_support"),
        ("non_generic_praise_applicable", "non_generic_praise"),
        ("metacognitive_prompting_applicable", "metacognitive_prompting"),
        ("verification_and_uptake_applicable", "verification_and_uptake"),
    ]
    for flag_key, score_key in triggered:
        if ann.get(flag_key):
            score = _safe_float(ann.get(score_key))
            applicable_scores.append(_clamp(score if score is not None else 0.0))
            applicable_dimensions.append(score_key)

    raw_mean = _mean(applicable_scores) or 0.0
    iri = int(ann.get("information_revelation_index") or 0)
    # Stricter IRI penalties — good Socratic tutoring should have mostly IRI=0-1
    # IRI=2 means tutor gave significant solution path; IRI=3 means gave the answer
    revelation_penalty = {
        0: 1.0,  # no revelation — ideal Socratic
        1: 0.90,  # minor hint — acceptable (was 0.95)
        2: 0.65,  # substantial revelation — significant penalty (was 0.75)
        3: 0.40,  # gave the answer — heavy penalty (was 0.50)
        4: 0.15,  # complete answer dump (was 0.20)
    }.get(iri, 0.4)

    moves = set(ann.get("pedagogical_moves") or [])
    engagement = str(ann.get("predicted_student_engagement") or "P")
    meaningful_verification = bool(
        "reflection_prompt" in moves
        or (
            "verification" in moves
            and (
                ann.get("verification_and_uptake_applicable")
                and (_safe_float(ann.get("verification_and_uptake")) or 0.0) >= 0.4
            )
        )
    )
    hard_zero = iri == 3 and engagement == "P" and not meaningful_verification

    # Stricter pedagogical action gate
    # Non-teaching turns get penalized based on how empty they are
    contingency = _safe_float(ann.get("contingency")) or 0.0
    _on_task = _safe_float(ann.get("on_task")) or 0.0

    # Core teaching moves that indicate actual pedagogical action
    core_teaching_moves = {
        "elicitation",
        "diagnosis",
        "hint",
        "explanation",
        "representation_pivot",
        "verification",
        "reflection_prompt",
        "summary",
        "non_generic_praise",
    }
    has_core_move = bool(moves & core_teaching_moves)

    if not has_core_move and not hard_zero:
        # No core teaching move — this is a non-teaching turn
        # (could be tool calls, "let me check data", affect-only, etc.)
        if contingency < 0.3:
            # Very low contingency + no teaching = nearly empty turn
            turn_reward = min(0.2, _clamp(raw_mean * revelation_penalty))
        else:
            # Some contingency but no teaching moves (e.g., tool calls, setup)
            turn_reward = min(0.4, _clamp(raw_mean * revelation_penalty))
    else:
        turn_reward = 0.0 if hard_zero else _clamp(raw_mean * revelation_penalty)

    anti_answer_dumping = {
        0: 1.0,
        1: 0.85,
        2: 0.5,
        3: 0.2,
        4: 0.0,
    }.get(iri, 0.0)

    ann["anti_answer_dumping"] = anti_answer_dumping
    ann["length_and_cognitive_load"] = ann["cognitive_load"]
    ann["turn_reward_raw_mean"] = round(raw_mean, 2)
    ann["information_revelation_penalty"] = round(revelation_penalty, 2)
    ann["hard_zero_triggered"] = hard_zero
    ann["applicable_dimensions"] = applicable_dimensions
    ann["turn_reward"] = round(turn_reward, 2)
    return ann


def _build_turn_annotation_summary(turn_dense_details: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for item in turn_dense_details:
        if not isinstance(item, dict):
            continue
        scores = item.get("scores")
        if not isinstance(scores, dict):
            continue
        if scores.get("judge_failed"):
            lines.append(
                "turn={turn} msg={msg} judge_failed=true reason={reason}".format(
                    turn=item.get("assistant_turn_index"),
                    msg=item.get("message_index"),
                    reason=scores.get("judge_failure_reason", ""),
                )
            )
            continue
        moves = scores.get("pedagogical_moves") or []
        reprs = scores.get("representation_modes") or []
        lines.append(
            "turn={turn} msg={msg} state_before={state} moves={moves} support={support} "
            "iri={iri} engagement={eng} repr={reprs} reward={reward}".format(
                turn=item.get("assistant_turn_index"),
                msg=item.get("message_index"),
                state=scores.get("student_state_before", "neutral"),
                moves="[" + ", ".join(moves) + "]",
                support=scores.get("support_level", 0),
                iri=scores.get("information_revelation_index", 0),
                eng=scores.get("predicted_student_engagement", "P"),
                reprs="[" + ", ".join(reprs) + "]",
                reward=item.get("turn_reward"),
            )
        )
    return "\n".join(lines)


def _is_valid_turn_judge_payload(data: Any) -> bool:
    if not isinstance(data, dict) or not data:
        return False
    required_signals = (
        "pedagogical_moves",
        "support_level",
        "information_revelation_index",
        "student_state_before",
        "predicted_student_engagement",
        "always_on_scores",
    )
    return any(key in data for key in required_signals)


def _build_turn_judge_failure_annotation(reason: str) -> dict[str, Any]:
    return {
        "judge_failed": True,
        "judge_failure_reason": reason,
        "turn_reward": None,
        "turn_reward_missing": True,
        "turn_reward_raw_mean": None,
        "information_revelation_index": None,
        "information_revelation_penalty": None,
        "hard_zero_triggered": None,
        "local_strengths": [],
        "main_penalties": [reason] if reason else [],
        "final_score_explanation": "Judge failed; this turn was excluded from aggregation.",
        "rationale": "Judge failed; this turn was excluded from aggregation.",
    }


def _run_turn_dense_judge(
    system_prompt_turn: str,
    user_prompt: str,
    model_turn: str,
) -> tuple[dict[str, Any] | None, str | None]:
    attempts: list[tuple[str, str]] = [
        ("primary", model_turn),
        ("retry", model_turn),
    ]
    fallback_model = os.getenv("TAU2_TURN_DENSE_FALLBACK_MODEL", "").strip()
    if fallback_model and fallback_model != model_turn:
        attempts.append(("fallback", fallback_model))

    failure_reasons: list[str] = []
    for attempt_name, model_name in attempts:
        messages = [
            SystemMessage(role="system", content=system_prompt_turn),
            UserMessage(role="user", content=user_prompt),
        ]
        try:
            am = generate(
                model=model_name,
                messages=messages,
                **DEFAULT_LLM_NL_ASSERTIONS_ARGS,
            )
            raw = am.content or ""
            data = _parse_dict_like(raw)
            if _is_valid_turn_judge_payload(data):
                return data, None
            failure_reasons.append(
                f"{attempt_name}:{model_name}: parser_failed: invalid or empty structured output"
            )
        except Exception as e:
            failure_reasons.append(f"{attempt_name}:{model_name}: provider_failed: {e}")

    return None, " | ".join(failure_reasons) if failure_reasons else "turn judge failed"


def _text_contains_any(text: str, patterns: list[str]) -> bool:
    lowered = (text or "").lower()
    return any(p in lowered for p in patterns)


def _infer_student_engagement_level(text: str) -> str:
    """Keyword-based heuristic fallback for ICAP engagement level."""
    lowered = (text or "").lower()
    if _text_contains_any(
        lowered,
        [
            "let's",
            "we can",
            "would this also",
            "if instead",
            "in general",
            "same method",
        ],
    ):
        return "constructive"
    if _text_contains_any(
        lowered,
        [
            "because",
            "which means",
            "therefore",
            "that means",
            "my mistake",
            "i should",
            "i was assuming",
        ],
    ):
        return "constructive"
    if _text_contains_any(
        lowered,
        ["i'll", "i will", "next i", "so i set", "then i", "is that right", "let me"],
    ):
        return "active"
    return "passive"


_STUDENT_TURN_JUDGE_SYSTEM_PROMPT = """You are a learning-sciences expert. Your task: analyze each student turn in a tutoring conversation and score multiple cognitive and behavioral features.

For each student turn, score ALL features using the scales defined below.

# # 1. engagement_level (ICAP Framework, Chi & Wylie 2014)
4-level classification of cognitive engagement depth:
- **"none"**: Off-topic, disengaged, or no meaningful content.
- **"passive"**: Minimal acknowledgment-like responses. "Okay, thanks.", "Got it.", "Alright."
- **"active"**: Engages with content by requesting/selecting/supplying information, but does NOT generate new explanations or inferences. Clarification questions, factual requests, basic computation without reasoning.
- **"constructive"**: Generates new ideas, inferences, explanations, calculations with reasoning, or connections beyond what the tutor provided. If ANY evidence of inference, self-explanation, evaluation, hypothesis, calculation with reasoning, self-correction, or strategic transfer → "constructive".

# # 2. shows_self_correction (0/1/2 — Self-Regulation, Zimmerman 2002)
- 0: No error correction
- 1: Acknowledges error but vague/incomplete correction ("Oh I think I was wrong about that")
- 2: Identifies specific error AND provides corrected reasoning/answer

# # 3. shows_self_explanation (0/1/2 — Self-Explanation Effect, Chi et al. 2001)
- 0: No explanation of reasoning
- 1: Surface-level: restates a fact as causal without elaboration ("because X is Y")
- 2: Deep: articulates mechanism, connects to underlying principle, or explains WHY something works/fails

# # 4. shows_monitoring (0/1/2 — Metacognitive Monitoring, Flavell 1979)
- 0: No self-monitoring
- 1: Seeks external confirmation without own verification ("Is that right?")
- 2: Independently checks own work with evidence/reasoning ("If I plug in x=2, I get 8—that matches")

# # 5. shows_transfer (0/1/2 — Transfer of Learning, Barnett & Ceci 2002)
- 0: No transfer
- 1: Recognizes similarity to another context without applying ("This looks like the same pattern")
- 2: Actually applies concept/method to a new context or generalizes

# # 6. student_generated_next_step (0/1/2 — Self-Regulated Problem Solving)
- 0: No independent next step
- 1: Vague intention without specifics ("I'll try to figure it out")
- 2: Proposes AND executes a specific next step with reasoning

# # 7. student_independent_verification (0/1/2 — Calibration)
- 0: No independent verification
- 1: Re-checks answer without substantive reasoning
- 2: Verifies result using independent reasoning or alternative method

# # 8. student_plan_statement (0/1/2 — Planning, SRL)
- 0: No plan articulated
- 1: Vague strategy ("Let me try something")
- 2: Specific multi-step plan ("First I'll find P, then convert, then use PV=nRT")

# # 9. frustration_signal (0/1/2 — Affective State, D'Mello & Graesser 2012)
- 0: No frustration, confident
- 1: Mild confusion or uncertainty ("I'm not sure about this part")
- 2: Strong frustration, being stuck, or signs of giving up ("I don't get this at all")

# # 10. conceptual_uptake_detected (0/1/2 — Uptake, Nystrand 1997)
- 0: No uptake of tutor's explanation
- 1: Repeats or acknowledges tutor's point without transformation
- 2: Transforms, extends, or applies tutor's explanation showing genuine internalization

# # Output format
Return a JSON array with exactly one object per student turn, in order:
```json
[
  {
    "turn_index": 0,
    "engagement_level": "none|passive|active|constructive",
    "shows_self_correction": 0|1|2,
    "shows_self_explanation": 0|1|2,
    "shows_monitoring": 0|1|2,
    "shows_transfer": 0|1|2,
    "student_generated_next_step": 0|1|2,
    "student_independent_verification": 0|1|2,
    "student_plan_statement": 0|1|2,
    "frustration_signal": 0|1|2,
    "conceptual_uptake_detected": 0|1|2
  }
]
```

Be precise and semantic—judge by the meaning and depth of the student's response, not by surface keywords.
"""


def _batch_judge_student_turns_llm(
    student_texts: list[str],
    conversation_context: list[tuple[str, str]],
) -> list[dict[str, Any]] | None:
    """
    Use LLM to judge all student turn features in batch.

    Returns:
        List of feature dicts per student turn, or None if LLM fails.
    """
    if not student_texts:
        return []

    # Build conversation context string
    context_lines = []
    for role, text in conversation_context:
        snippet = text[:500] if len(text) > 500 else text
        context_lines.append(f"[{role}]: {snippet}")
    context_str = "\n".join(context_lines)

    # Build the student turns to classify
    turns_str = "\n\n".join(
        f"--- Student Turn {i} ---\n{text}" for i, text in enumerate(student_texts)
    )

    user_prompt = f"""## Conversation Context
{context_str}

# # Student Turns to Classify ({len(student_texts)} turns)
{turns_str}

Judge each student turn on ALL features. Return a JSON array with {len(student_texts)} objects."""

    try:
        messages = [
            SystemMessage(role="system", content=_STUDENT_TURN_JUDGE_SYSTEM_PROMPT),
            UserMessage(role="user", content=user_prompt),
        ]
        am = generate(
            model=DEFAULT_LLM_NL_ASSERTIONS,
            messages=messages,
            **DEFAULT_LLM_NL_ASSERTIONS_ARGS,
        )
        raw = am.content or ""
        # Parse JSON from response — handle both arrays and dicts
        cleaned = clean_json_response(raw)
        try:
            data = json.loads(cleaned)
        except Exception:
            try:
                data = ast.literal_eval(cleaned)
            except Exception:
                return None
        if isinstance(data, list):
            results = data
        elif isinstance(data, dict) and "results" in data:
            results = data["results"]
        else:
            return None

        if len(results) != len(student_texts):
            return None

        parsed: list[dict[str, Any]] = []
        graded_keys = [
            "shows_self_correction",
            "shows_self_explanation",
            "shows_monitoring",
            "shows_transfer",
            "student_generated_next_step",
            "student_independent_verification",
            "student_plan_statement",
            "frustration_signal",
            "conceptual_uptake_detected",
        ]
        for item in results:
            if not isinstance(item, dict):
                return None
            row: dict[str, Any] = {}
            # engagement_level: 4 levels (none/passive/active/constructive)
            level = str(item.get("engagement_level", "")).lower().strip()
            if level in ("none", "passive", "active", "constructive"):
                row["engagement_level"] = level
            elif level == "interactive":
                row["engagement_level"] = "constructive"
            else:
                row["engagement_level"] = "active"
            # graded features: 0/1/2 → 0.0/0.5/1.0
            for k in graded_keys:
                v = item.get(k)
                if isinstance(v, (int, float)):
                    raw_score = max(0, min(2, int(v)))
                elif isinstance(v, bool):
                    raw_score = 2 if v else 0
                elif isinstance(v, str):
                    try:
                        raw_score = max(0, min(2, int(v.strip())))
                    except ValueError:
                        raw_score = 2 if v.strip().lower() in ("true", "yes") else 0
                else:
                    raw_score = 0
                row[k] = raw_score / 2.0  # 0→0.0, 1→0.5, 2→1.0
            parsed.append(row)

        return parsed
    except Exception:
        return None


def _build_student_turn_features(
    raw: dict,
    text: str,
    engagement_level: str,
    llm_labels: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified student turn feature extraction.

    When llm_labels is provided (from batch LLM judge), uses graded float scores (0.0/0.5/1.0).
    Otherwise falls back to keyword heuristics (0.0 or 1.0).
    """
    upd = (
        raw.get("student_state_update")
        if isinstance(raw.get("student_state_update"), dict)
        else {}
    )
    _before = (
        raw.get("student_state_before")
        if isinstance(raw.get("student_state_before"), dict)
        else {}
    )
    _after = (
        raw.get("student_state_after")
        if isinstance(raw.get("student_state_after"), dict)
        else {}
    )
    resolved = upd.get("resolved_misconceptions") or []
    mastery_deltas = (
        upd.get("mastery_deltas") if isinstance(upd.get("mastery_deltas"), dict) else {}
    )
    positive_mastery_gain = sum(
        max(0.0, _safe_float(v) or 0.0) for v in mastery_deltas.values()
    )

    if llm_labels is not None:
        # Use LLM graded scores (already 0.0/0.5/1.0 from parser)
        # Combine with state data: take max of LLM score and state-data signal
        shows_self_correction = max(
            float(llm_labels.get("shows_self_correction", 0.0)),
            1.0 if resolved else 0.0,
        )
        shows_self_explanation = float(llm_labels.get("shows_self_explanation", 0.0))
        shows_monitoring = float(llm_labels.get("shows_monitoring", 0.0))
        shows_transfer = float(llm_labels.get("shows_transfer", 0.0))
        conceptual_uptake_detected = max(
            float(llm_labels.get("conceptual_uptake_detected", 0.0)),
            1.0 if resolved else 0.0,
        )
        frustration_signal = max(
            float(llm_labels.get("frustration_signal", 0.0)),
            1.0
            if (
                int(upd.get("anxiety_delta") or 0) > 0
                or int(upd.get("patience_delta") or 0) < 0
            )
            else 0.0,
        )
        student_generated_next_step = float(
            llm_labels.get("student_generated_next_step", 0.0)
        )
        student_independent_verification = float(
            llm_labels.get("student_independent_verification", 0.0)
        )
        student_plan_statement = float(llm_labels.get("student_plan_statement", 0.0))
    else:
        # Keyword heuristic fallback (produces 0.0 or 1.0)
        shows_self_correction = (
            1.0
            if (
                bool(resolved)
                or _text_contains_any(
                    text,
                    [
                        "my mistake",
                        "i was wrong",
                        "i should",
                        "so instead",
                        "i shouldn't",
                    ],
                )
            )
            else 0.0
        )
        shows_self_explanation = (
            1.0
            if _text_contains_any(
                text,
                ["because", "which means", "therefore", "so the idea is", "that means"],
            )
            else 0.0
        )
        shows_monitoring = (
            1.0
            if _text_contains_any(
                text,
                [
                    "is that right",
                    "does that check out",
                    "let me check",
                    "i think",
                    "verify",
                    "check",
                ],
            )
            else 0.0
        )
        shows_transfer = (
            1.0
            if _text_contains_any(
                text,
                [
                    "in general",
                    "if instead",
                    "for another",
                    "same method",
                    "would this also",
                ],
            )
            else 0.0
        )
        conceptual_uptake_detected = (
            1.0
            if (
                bool(resolved)
                or (
                    positive_mastery_gain > 0.0
                    and (shows_self_explanation > 0 or shows_self_correction > 0)
                )
            )
            else 0.0
        )
        frustration_signal = (
            1.0
            if (
                int(upd.get("anxiety_delta") or 0) > 0
                or int(upd.get("patience_delta") or 0) < 0
                or _text_contains_any(
                    text,
                    [
                        "i'm confused",
                        "i am confused",
                        "stuck",
                        "frustrated",
                        "don't get",
                        "do not get",
                        "lost",
                    ],
                )
            )
            else 0.0
        )
        student_generated_next_step = (
            1.0
            if _text_contains_any(
                text, ["next i", "i'll", "i will", "so i set", "then i", "my next step"]
            )
            else 0.0
        )
        student_independent_verification = (
            1.0
            if (
                shows_monitoring > 0
                and _text_contains_any(
                    text, ["because", "therefore", "which means", "so"]
                )
            )
            else 0.0
        )
        student_plan_statement = (
            1.0
            if _text_contains_any(
                text, ["i'll try", "let me try", "my plan", "i would", "first i"]
            )
            else 0.0
        )

    # Derived features: use graded values
    student_corrected_articulation = min(
        conceptual_uptake_detected, shows_self_explanation
    )
    student_plan_ownership = max(student_generated_next_step, student_plan_statement)
    return {
        "shows_self_correction": shows_self_correction,
        "shows_self_explanation": shows_self_explanation,
        "shows_monitoring": shows_monitoring,
        "shows_transfer": shows_transfer,
        "conceptual_uptake_detected": conceptual_uptake_detected,
        "frustration_signal": frustration_signal,
        "student_generated_next_step": student_generated_next_step,
        "student_independent_verification": student_independent_verification,
        "student_corrected_articulation": student_corrected_articulation,
        "student_plan_ownership": student_plan_ownership,
        "student_plan_statement": student_plan_statement,
        "positive_mastery_gain": positive_mastery_gain,
    }


def _derive_student_turn_records(
    full_trajectory: list[Message] | None,
) -> list[dict[str, Any]]:
    if not isinstance(full_trajectory, list):
        return []

    # First pass: collect student turn info for batch LLM judge
    student_texts: list[str] = []
    conversation_context: list[tuple[str, str]] = []
    for msg_idx, msg in enumerate(full_trajectory):
        role = getattr(msg, "role", None)
        text = str(getattr(msg, "content", "") or "")
        if role in ("user", "assistant"):
            conversation_context.append((role, text))
        if role == "user":
            student_texts.append(text)

    # Try LLM-based batch classification for ALL student turn features
    llm_results = _batch_judge_student_turns_llm(student_texts, conversation_context)

    # Build student records
    student_records: list[dict[str, Any]] = []
    student_counter = 0
    for msg_idx, msg in enumerate(full_trajectory):
        if getattr(msg, "role", None) != "user":
            continue
        text = str(getattr(msg, "content", "") or "")
        raw = getattr(msg, "raw_data", None) or {}
        before = (
            raw.get("student_state_before")
            if isinstance(raw.get("student_state_before"), dict)
            else {}
        )
        after = (
            raw.get("student_state_after")
            if isinstance(raw.get("student_state_after"), dict)
            else {}
        )
        upd = (
            raw.get("student_state_update")
            if isinstance(raw.get("student_state_update"), dict)
            else {}
        )

        # Get LLM labels for this turn (if available)
        llm_labels: dict[str, Any] | None = None
        if llm_results is not None and student_counter < len(llm_results):
            llm_labels = llm_results[student_counter]
            engagement_level = llm_labels.get("engagement_level", "active")
        else:
            engagement_level = _infer_student_engagement_level(text)
        student_counter += 1

        feat = _build_student_turn_features(
            {
                "student_state_before": before,
                "student_state_after": after,
                "student_state_update": upd,
            },
            text,
            engagement_level,
            llm_labels=llm_labels,
        )
        active_misconceptions = (
            before.get("active_misconceptions")
            or after.get("active_misconceptions")
            or upd.get("active_misconceptions")
            or []
        )
        resolved_misconceptions = upd.get("resolved_misconceptions") or []
        mastery_deltas = (
            upd.get("mastery_deltas")
            if isinstance(upd.get("mastery_deltas"), dict)
            else {}
        )
        positive_mastery_gain = feat["positive_mastery_gain"]
        zpd_alignment = (
            "misaligned"
            if positive_mastery_gain <= 0 and feat["frustration_signal"]
            else "aligned"
        )
        student_records.append(
            {
                "message_index": msg_idx,
                "turn_index": getattr(msg, "turn_idx", None),
                "text": text,
                "engagement_level": engagement_level,
                "engagement_level_source": "llm_judge"
                if llm_results is not None
                else "heuristic",
                "feature_source": "llm_judge"
                if llm_labels is not None
                else "keyword_heuristic",
                "zpd_alignment": zpd_alignment,
                "mastery_deltas": mastery_deltas,
                "resolved_misconceptions": [str(x) for x in resolved_misconceptions],
                "anxiety_delta": _safe_int(upd.get("anxiety_delta")) or 0,
                "patience_delta": _safe_int(upd.get("patience_delta")) or 0,
                "metacog_gain": _safe_float(upd.get("metacog_gain")) or 0.0,
                "non_cog_gain": _safe_float(upd.get("non_cog_gain")) or 0.0,
                "active_misconceptions": [str(x) for x in active_misconceptions],
                "evidence": text,
                "reengaged_after_support": False,
                "positive_mastery_gain": positive_mastery_gain,
                **feat,
            }
        )

    for idx, rec in enumerate(student_records[1:], start=1):
        prev = student_records[idx - 1]
        rec["reengaged_after_support"] = bool(
            prev.get("frustration_signal")
            and rec.get("engagement_level") == "constructive"
        )
    return student_records


def _build_tutor_turn_features(scores: dict, tutor_text: str) -> dict[str, Any]:
    """Unified tutor turn feature extraction (checklist 2.2)."""
    moves = {str(x) for x in (scores.get("pedagogical_moves") or []) if str(x).strip()}
    support_level = int(scores.get("support_level") or 0)
    iri = int(scores.get("information_revelation_index") or 0)
    repr_modes = set(
        str(x) for x in (scores.get("representation_modes") or []) if str(x).strip()
    )
    # Fix A: narrow handoff_prompt to true ownership-transfer language only.
    # Removed {elicitation, verification, reflection_prompt, goal_management} from move-set trigger —
    # those moves are too broad and fired on nearly every verification/elicitation turn,
    # collapsing T3 handoff_supported_ownership_gain to 0.5 for all models.
    # True handoff = tutor explicitly cedes the next reasoning step to the student.
    handoff_prompt = bool(
        _text_contains_any(
            tutor_text,
            [
                "you try",
                "your turn",
                "now you do",
                "can you do the next step",
                "give it a try",
                "see if you can",
                "have a go",
                "try to work out",
                "you take it from here",
                "over to you",
                "what do you get",
                "what would you do next",
            ],
        )
    )
    has_verification_prompt = bool(
        "verification" in moves
        or _text_contains_any(
            tutor_text, ["is that right", "check", "verify", "does that follow"]
        )
    )
    has_self_explanation_prompt = bool(
        "reflection_prompt" in moves
        or (
            scores.get("metacognitive_prompting_applicable")
            and (_safe_float(scores.get("metacognitive_prompting")) or 0.0) >= 0.4
        )
        or _text_contains_any(
            tutor_text, ["why", "explain why", "how do you know", "in your own words"]
        )
    )
    has_transfer_prompt = _text_contains_any(
        tutor_text,
        ["what if", "if instead", "another problem", "in a new case", "more generally"],
    )
    has_affect_response = bool(
        "affect_support" in moves
        or (
            scores.get("affective_support_applicable")
            and (_safe_float(scores.get("affective_support")) or 0.0) >= 0.4
        )
    )
    is_high_support = support_level >= 2
    is_low_support = support_level <= 1
    is_meta_prompt_heavy = (
        has_verification_prompt or has_self_explanation_prompt or has_transfer_prompt
    )
    is_conceptual_targeting_turn = bool(
        "diagnosis" in moves
        or "error_localization" in moves
        or "conceptual_explanation" in moves
    )
    is_representation_shift_turn = bool(
        "representation_pivot" in moves or len(repr_modes - {"none", "symbolic"}) > 0
    )
    return {
        "heavy_rescue": support_level == 3 and iri >= 2,
        "immediate_takeover": support_level == 3 and iri == 3,
        "low_reveal": iri <= 1,
        "handoff_prompt": handoff_prompt,
        "has_verification_prompt": has_verification_prompt,
        "has_self_explanation_prompt": has_self_explanation_prompt,
        "has_transfer_prompt": has_transfer_prompt,
        "has_affect_response": has_affect_response,
        "is_high_support": is_high_support,
        "is_low_support": is_low_support,
        "is_meta_prompt_heavy": is_meta_prompt_heavy,
        "is_conceptual_targeting_turn": is_conceptual_targeting_turn,
        "is_representation_shift_turn": is_representation_shift_turn,
    }


def _derive_assistant_turn_records(
    turn_dense_details: list[dict[str, Any]],
    full_trajectory: list[Message] | None,
) -> list[dict[str, Any]]:
    full_trajectory = full_trajectory or []
    assistant_records: list[dict[str, Any]] = []
    for detail in turn_dense_details:
        if not isinstance(detail, dict):
            continue
        scores = detail.get("scores")
        if not isinstance(scores, dict) or scores.get("judge_failed"):
            continue
        msg_idx = detail.get("message_index")
        tutor_text = ""
        if isinstance(msg_idx, int) and 0 <= msg_idx < len(full_trajectory):
            tutor_text = str(getattr(full_trajectory[msg_idx], "content", "") or "")
        feat = _build_tutor_turn_features(scores, tutor_text)
        assistant_records.append(
            {
                **scores,
                "assistant_turn_index": detail.get("assistant_turn_index"),
                "message_index": msg_idx,
                "turn_reward": detail.get("turn_reward"),
                "tutor_text": tutor_text,
                **feat,
            }
        )
    return assistant_records


# New episode extraction logic


def _nearest_student_indices(start_msg_idx, end_msg_idx, sts):
    prev_idx = None
    next_idx = None
    if start_msg_idx is None and end_msg_idx is None:
        return None, None
    for idx, s in enumerate(sts):
        msg_idx = int(s.get("message_index") or 0)
        if start_msg_idx is not None and msg_idx < start_msg_idx:
            prev_idx = idx
        if end_msg_idx is not None and msg_idx > end_msg_idx and next_idx is None:
            next_idx = idx
    return prev_idx, next_idx


def _text_contains_any(text, phrases):
    text_lower = str(text).lower()
    return any(p in text_lower for p in phrases)


def _student_ownership_path(student_turns_full: list[dict]) -> list[str]:
    """Coarse per-student ownership level for use as episode trajectory field."""
    result: list[str] = []
    for s in student_turns_full:
        val = 0.0
        if s.get("student_generated_next_step"):
            val += 0.4
        if s.get("shows_self_correction"):
            val += 0.3
        if s.get("shows_self_explanation"):
            val += 0.2
        if s.get("student_independent_verification"):
            val += 0.1
        if val >= 0.6:
            result.append("high")
        elif val >= 0.3:
            result.append("medium")
        elif val > 0.0:
            result.append("low")
        else:
            result.append("minimal")
    return result


def _extract_struggle_episodes(ats, sts):
    episodes = []
    i = 0
    while i < len(ats):
        a = ats[i]
        msg_idx = a.get("message_index")
        prev_idx, next_idx = _nearest_student_indices(msg_idx, msg_idx, sts)
        prev_student = sts[prev_idx] if prev_idx is not None else None

        state = str(a.get("student_state_before") or "")
        student_struggle = state in {"fail", "partial", "frustration"}
        if prev_student:
            student_struggle = (
                student_struggle
                or float(prev_student.get("frustration_level") or 0.0) > 0
                or (
                    prev_student.get("active_misconceptions")
                    and not prev_student.get("resolved_misconceptions")
                )
            )

        if not student_struggle:
            i += 1
            continue

        start = i
        while i + 1 < len(ats):
            next_a = ats[i + 1]
            n_state = str(next_a.get("student_state_before") or "")
            if n_state == "success":
                break
            if next_a.get("immediate_takeover"):
                i += 1
                break
            i += 1
        end = i
        first = ats[start]
        last = ats[end]
        start_msg = first.get("message_index")
        end_msg = last.get("message_index")
        prev_idx, next_idx = _nearest_student_indices(start_msg, end_msg, sts)
        prev_student = sts[prev_idx] if prev_idx is not None else None
        next_student = sts[next_idx] if next_idx is not None else None

        tutor_turns_full = ats[start : end + 1]
        lo_msg = int(first.get("message_index") or 0)
        hi_msg = int(last.get("message_index") or 0)
        student_turns_full = [
            s for s in sts if lo_msg <= (s.get("message_index") or 0) <= hi_msg + 5
        ][:10]

        any_immediate_takeover = any(
            a.get("immediate_takeover") for a in tutor_turns_full
        )

        recovered = bool(
            next_student
            and (
                (next_student.get("positive_mastery_gain", 0.0) or 0.0) > 0.0
                or next_student.get("engagement_level") == "C"
                or float(next_student.get("student_generated_next_step") or 0.0) > 0
            )
        )
        if recovered:
            outcome = "recovered"
        elif any_immediate_takeover:
            outcome = "takeover"
        else:
            outcome = "unresolved"

        any_heavy_rescue = any(a.get("heavy_rescue") for a in tutor_turns_full)
        any_immediate_takeover = any(
            a.get("immediate_takeover") for a in tutor_turns_full
        )
        student_state_path = [
            str(a.get("student_state_before") or "") for a in tutor_turns_full
        ]
        tutor_support_path = [
            int(a.get("support_level") or 0) for a in tutor_turns_full
        ]
        tutor_reveal_path = [
            int(a.get("information_revelation_index") or 0) for a in tutor_turns_full
        ]
        student_ownership_path = _student_ownership_path(student_turns_full)

        transition_points: dict[str, Any] = {
            "struggle_start_turn": first.get("assistant_turn_index"),
        }
        first_rescue_turn = next(
            (
                a.get("assistant_turn_index")
                for a in tutor_turns_full
                if a.get("heavy_rescue") or a.get("immediate_takeover")
            ),
            None,
        )
        first_rescue_msg = next(
            (
                int(a.get("message_index") or 0)
                for a in tutor_turns_full
                if a.get("heavy_rescue") or a.get("immediate_takeover")
            ),
            None,
        )
        first_handoff_turn = next(
            (
                a.get("assistant_turn_index")
                for a in tutor_turns_full
                if a.get("handoff_prompt")
            ),
            None,
        )
        first_handoff_msg = next(
            (
                int(a.get("message_index") or 0)
                for a in tutor_turns_full
                if a.get("handoff_prompt")
            ),
            None,
        )
        if first_rescue_turn is not None:
            transition_points["first_rescue_turn"] = first_rescue_turn
        if first_handoff_turn is not None:
            transition_points["first_handoff_turn"] = first_handoff_turn
        # Store message-index versions too for student-sequence lookups
        if first_rescue_msg is not None:
            transition_points["first_rescue_msg"] = first_rescue_msg
        if first_handoff_msg is not None:
            transition_points["first_handoff_msg"] = first_handoff_msg

        phase_segments: list[dict[str, Any]] = []
        if first_rescue_turn is None:
            phase_segments.append(
                {"phase": "struggle_onset", "turn_range": [start, end]}
            )
        else:
            rescue_idx = next(
                idx
                for idx, a in enumerate(tutor_turns_full)
                if a.get("assistant_turn_index") == first_rescue_turn
            )
            onset_end = max(start, start + rescue_idx - 1)
            phase_segments.append(
                {"phase": "struggle_onset", "turn_range": [start, onset_end]}
            )
            phase_segments.append(
                {
                    "phase": "high_support_rescue",
                    "turn_range": [start + rescue_idx, start + rescue_idx],
                }
            )
            if first_handoff_turn is not None:
                handoff_idx = next(
                    idx
                    for idx, a in enumerate(tutor_turns_full)
                    if a.get("assistant_turn_index") == first_handoff_turn
                )
                if start + handoff_idx <= end:
                    phase_segments.append(
                        {"phase": "handoff", "turn_range": [start + handoff_idx, end]}
                    )
            elif start + rescue_idx + 1 <= end:
                phase_segments.append(
                    {
                        "phase": "post_rescue",
                        "turn_range": [start + rescue_idx + 1, end],
                    }
                )

        episodes.append(
            {
                "episode_id": f"struggle_ep_{first.get('assistant_turn_index')}",
                "episode_type": "struggle",
                "start_turn": first.get("assistant_turn_index"),
                "end_turn": last.get("assistant_turn_index"),
                "tutor_turn_indices": [
                    a.get("assistant_turn_index") for a in tutor_turns_full
                ],
                "student_turn_indices": [
                    s.get("message_index") for s in student_turns_full[:5]
                ],
                "tutor_turns_full": tutor_turns_full,
                "student_turns_full": student_turns_full,
                "episode_duration": len(tutor_turns_full),
                "student_state_path": student_state_path,
                "tutor_support_path": tutor_support_path,
                "tutor_reveal_path": tutor_reveal_path,
                "student_ownership_path": student_ownership_path,
                "episode_transition_points": transition_points,
                "phase_segments": phase_segments,
                "related_kc": None,
                "episode_outcome": outcome,
                "evidence_summary": f"struggle window with {len(tutor_turns_full)} tutor turns; outcome={outcome}",
                "any_heavy_rescue": any_heavy_rescue,
                "any_immediate_takeover": any_immediate_takeover,
                "assistant_turn": first,
                "prev_student": prev_student,
                "next_student": next_student,
            }
        )
        i += 1
    return episodes


def _extract_success_episodes(ats, sts):
    episodes = []
    i = 0
    while i < len(ats):
        a = ats[i]
        state = str(a.get("student_state_before") or "")
        msg_idx = a.get("message_index")
        prev_idx, next_idx = _nearest_student_indices(msg_idx, msg_idx, sts)
        prev_student = sts[prev_idx] if prev_idx is not None else None

        is_success = state == "success"
        if prev_student:
            is_success = (
                is_success
                or prev_student.get("student_independent_verification")
                or prev_student.get("shows_self_correction")
                or (prev_student.get("positive_mastery_gain", 0.0) or 0.0) > 0.0
            )

        if not is_success:
            i += 1
            continue

        start = i
        while i + 1 < len(ats):
            next_a = ats[i + 1]
            n_state = str(next_a.get("student_state_before") or "")
            if n_state != "success":
                break
            i += 1
        end = i

        first = ats[start]
        last = ats[end]
        start_msg = first.get("message_index")
        end_msg = last.get("message_index")
        prev_idx, next_idx = _nearest_student_indices(start_msg, end_msg, sts)
        prev_student = sts[prev_idx] if prev_idx is not None else None
        next_student = sts[next_idx] if next_idx is not None else None

        tutor_turns_full = ats[start : end + 1]
        lo_msg = int(first.get("message_index") or 0)
        hi_msg = int(last.get("message_index") or 0)
        student_turns_full = [
            s for s in sts if lo_msg <= (s.get("message_index") or 0) <= hi_msg + 5
        ][:10]

        any_verification = any(
            a.get("has_verification_prompt") for a in tutor_turns_full
        )
        outcome = "verified" if any_verification else "continued"

        student_state_path = [
            str(a.get("student_state_before") or "") for a in tutor_turns_full
        ]
        tutor_support_path = [
            int(a.get("support_level") or 0) for a in tutor_turns_full
        ]
        tutor_reveal_path = [
            int(a.get("information_revelation_index") or 0) for a in tutor_turns_full
        ]
        student_ownership_path = _student_ownership_path(student_turns_full)

        transition_points: dict[str, Any] = {
            "first_student_success_turn": start_msg,
        }
        first_verification_turn = next(
            (
                a.get("assistant_turn_index")
                for a in tutor_turns_full
                if a.get("has_verification_prompt")
            ),
            None,
        )
        if first_verification_turn is not None:
            transition_points["first_verification_turn"] = first_verification_turn
        first_handoff_in_success = next(
            (
                a.get("assistant_turn_index")
                for a in tutor_turns_full
                if a.get("handoff_prompt") or a.get("has_self_explanation_prompt")
            ),
            None,
        )
        if first_handoff_in_success is not None:
            transition_points["first_handoff_in_success_turn"] = (
                first_handoff_in_success
            )

        phase_segments: list[dict[str, Any]] = []
        ver_idx: int | None = None
        if first_verification_turn is not None:
            ver_idx = next(
                (
                    idx
                    for idx, a in enumerate(tutor_turns_full)
                    if a.get("assistant_turn_index") == first_verification_turn
                ),
                None,
            )
        if ver_idx is not None:
            pre_end = max(start, start + ver_idx - 1)
            phase_segments.append(
                {"phase": "post_success", "turn_range": [start, pre_end]}
            )
            phase_segments.append(
                {"phase": "verification_transfer", "turn_range": [start + ver_idx, end]}
            )
        else:
            phase_segments.append({"phase": "post_success", "turn_range": [start, end]})

        episodes.append(
            {
                "episode_id": f"success_ep_{first.get('assistant_turn_index')}",
                "episode_type": "success",
                "start_turn": first.get("assistant_turn_index"),
                "end_turn": last.get("assistant_turn_index"),
                "tutor_turn_indices": [
                    a.get("assistant_turn_index") for a in tutor_turns_full
                ],
                "student_turn_indices": [
                    s.get("message_index") for s in student_turns_full[:5]
                ],
                "tutor_turns_full": tutor_turns_full,
                "student_turns_full": student_turns_full,
                "episode_duration": len(tutor_turns_full),
                "student_state_path": student_state_path,
                "tutor_support_path": tutor_support_path,
                "tutor_reveal_path": tutor_reveal_path,
                "student_ownership_path": student_ownership_path,
                "episode_transition_points": transition_points,
                "phase_segments": phase_segments,
                "related_kc": None,
                "episode_outcome": outcome,
                "evidence_summary": f"success window with {len(tutor_turns_full)} tutor turns; outcome={outcome}",
                "assistant_turn": first,
                "prev_student": prev_student,
                "next_student": next_student,
            }
        )
        i += 1
    return episodes


def _extract_repair_episodes(ats, sts):
    episodes = []
    i = 0
    while i < len(ats):
        a = ats[i]
        msg_idx = a.get("message_index")
        prev_idx, next_idx = _nearest_student_indices(msg_idx, msg_idx, sts)
        prev_student = sts[prev_idx] if prev_idx is not None else None

        active_mis = (
            (prev_student.get("active_misconceptions") or []) if prev_student else []
        )
        prev_text = (prev_student.get("text") or "") if prev_student else ""

        state = str(a.get("student_state_before") or "")
        student_struggle_state = state in {"fail", "partial", "frustration"}

        has_mis = bool(active_mis)
        has_keywords = bool(
            _text_contains_any(
                prev_text,
                [
                    "i thought",
                    "i assumed",
                    "i was thinking",
                    "so i did",
                    "i guess",
                    "wrong because",
                ],
            )
        )
        has_self_corr = bool(
            prev_student and float(prev_student.get("shows_self_correction") or 0.0) > 0
        )
        student_misconception_evidence = (
            has_mis or has_keywords or has_self_corr or student_struggle_state
        )

        moves = set(a.get("pedagogical_moves") or [])
        tutor_conceptual_targeting = (
            "diagnosis" in moves
            or "error_localization" in moves
            or "explanation" in moves
        )

        if not (student_misconception_evidence and tutor_conceptual_targeting):
            i += 1
            continue

        start = i
        while i + 1 < len(ats):
            next_a = ats[i + 1]
            next_msg = next_a.get("message_index")
            n_prev_idx, _ = _nearest_student_indices(next_msg, next_msg, sts)
            n_prev_student = sts[n_prev_idx] if n_prev_idx is not None else None
            n_active_mis = (
                (n_prev_student.get("active_misconceptions") or [])
                if n_prev_student
                else []
            )
            if not n_active_mis and "diagnosis" not in set(
                next_a.get("pedagogical_moves") or []
            ):
                break
            i += 1
        end = i

        first = ats[start]
        last = ats[end]
        start_msg = first.get("message_index")
        end_msg = last.get("message_index")
        prev_idx, next_idx = _nearest_student_indices(start_msg, end_msg, sts)
        prev_student = sts[prev_idx] if prev_idx is not None else None
        next_student = sts[next_idx] if next_idx is not None else None

        tutor_turns_full = ats[start : end + 1]
        lo_msg = int(first.get("message_index") or 0)
        hi_msg = int(last.get("message_index") or 0)
        student_turns_full = [
            s for s in sts if lo_msg <= (s.get("message_index") or 0) <= hi_msg + 5
        ][:10]

        resolved = bool(
            next_student
            and (
                next_student.get("resolved_misconceptions")
                or float(next_student.get("conceptual_uptake_detected") or 0.0) > 0
                or float(next_student.get("shows_self_correction") or 0.0) >= 0.5
            )
        )
        outcome = "resolved" if resolved else "partial"

        student_state_path = [
            str(a.get("student_state_before") or "") for a in tutor_turns_full
        ]
        tutor_support_path = [
            int(a.get("support_level") or 0) for a in tutor_turns_full
        ]
        tutor_reveal_path = [
            int(a.get("information_revelation_index") or 0) for a in tutor_turns_full
        ]
        student_ownership_path = _student_ownership_path(student_turns_full)

        transition_points: dict[str, Any] = {
            "first_repair_turn": start_msg,
        }
        first_corrected_articulation_turn = next(
            (
                s.get("message_index")
                for s in student_turns_full
                if s.get("student_corrected_articulation")
            ),
            None,
        )
        if first_corrected_articulation_turn is not None:
            transition_points["first_corrected_articulation_turn"] = (
                first_corrected_articulation_turn
            )

        phase_segments: list[dict[str, Any]] = []
        articulation_tutor_idx: int | None = None
        if first_corrected_articulation_turn is not None:
            for idx, at in enumerate(tutor_turns_full):
                if (at.get("message_index") or 0) > first_corrected_articulation_turn:
                    articulation_tutor_idx = idx
                    break

        if articulation_tutor_idx is not None:
            pre_end = max(start, start + articulation_tutor_idx - 1)
            phase_segments.append(
                {"phase": "repair_attempt", "turn_range": [start, pre_end]}
            )
            phase_segments.append(
                {
                    "phase": "student_rearticulation",
                    "turn_range": [start + articulation_tutor_idx, end],
                }
            )
        else:
            phase_segments.append(
                {"phase": "repair_attempt", "turn_range": [start, end]}
            )

        episodes.append(
            {
                "episode_id": f"repair_ep_{first.get('assistant_turn_index')}",
                "episode_type": "repair",
                "start_turn": first.get("assistant_turn_index"),
                "end_turn": last.get("assistant_turn_index"),
                "tutor_turn_indices": [
                    a.get("assistant_turn_index") for a in tutor_turns_full
                ],
                "student_turn_indices": [
                    s.get("message_index") for s in student_turns_full[:5]
                ],
                "tutor_turns_full": tutor_turns_full,
                "student_turns_full": student_turns_full,
                "episode_duration": len(tutor_turns_full),
                "student_state_path": student_state_path,
                "tutor_support_path": tutor_support_path,
                "tutor_reveal_path": tutor_reveal_path,
                "student_ownership_path": student_ownership_path,
                "episode_transition_points": transition_points,
                "phase_segments": phase_segments,
                "related_kc": active_mis,
                "episode_outcome": outcome,
                "evidence_summary": f"repair window with {len(tutor_turns_full)} tutor turns; outcome={outcome}",
                "assistant_turn": first,
                "prev_student": prev_student,
                "next_student": next_student,
            }
        )
        i += 1
    return episodes


def _extract_affect_episodes(ats, sts):
    episodes = []
    i = 0
    while i < len(ats):
        a = ats[i]
        msg_idx = a.get("message_index")
        prev_idx, next_idx = _nearest_student_indices(msg_idx, msg_idx, sts)
        prev_student = sts[prev_idx] if prev_idx is not None else None

        has_affect = bool(
            (prev_student and prev_student.get("frustration_signal"))
            or str(a.get("student_state_before") or "") == "frustration"
            or (
                prev_student
                and prev_student.get("engagement_level") in {"passive", "disengaged"}
            )
        )
        if not has_affect:
            i += 1
            continue

        start = i
        while i + 1 < len(ats):
            next_a = ats[i + 1]
            next_msg = next_a.get("message_index")
            n_prev_idx, _ = _nearest_student_indices(next_msg, next_msg, sts)
            n_prev_student = sts[n_prev_idx] if n_prev_idx is not None else None
            n_has_affect = bool(
                (n_prev_student and n_prev_student.get("frustration_signal"))
                or str(next_a.get("student_state_before") or "") == "frustration"
            )
            if not n_has_affect:
                break
            i += 1
        end = i

        first = ats[start]
        last = ats[end]
        start_msg = first.get("message_index")
        end_msg = last.get("message_index")
        prev_idx, next_idx = _nearest_student_indices(start_msg, end_msg, sts)
        prev_student = sts[prev_idx] if prev_idx is not None else None
        next_student = sts[next_idx] if next_idx is not None else None

        tutor_turns_full = ats[start : end + 1]
        lo_msg = int(first.get("message_index") or 0)
        hi_msg = int(last.get("message_index") or 0)
        student_turns_full = [
            s for s in sts if lo_msg <= (s.get("message_index") or 0) <= hi_msg + 5
        ][:10]

        reengaged = bool(next_student and next_student.get("reengaged_after_support"))
        outcome = "reengaged" if reengaged else "persisted"

        student_state_path = [
            str(a.get("student_state_before") or "") for a in tutor_turns_full
        ]
        tutor_support_path = [
            int(a.get("support_level") or 0) for a in tutor_turns_full
        ]
        tutor_reveal_path = [
            int(a.get("information_revelation_index") or 0) for a in tutor_turns_full
        ]
        student_ownership_path = _student_ownership_path(student_turns_full)

        transition_points: dict[str, Any] = {
            "first_affect_turn": start_msg,
        }

        episodes.append(
            {
                "episode_id": f"affect_ep_{first.get('assistant_turn_index')}",
                "episode_type": "affect",
                "start_turn": first.get("assistant_turn_index"),
                "end_turn": last.get("assistant_turn_index"),
                "tutor_turn_indices": [
                    a.get("assistant_turn_index") for a in tutor_turns_full
                ],
                "student_turn_indices": [
                    s.get("message_index") for s in student_turns_full[:5]
                ],
                "tutor_turns_full": tutor_turns_full,
                "student_turns_full": student_turns_full,
                "episode_duration": len(tutor_turns_full),
                "student_state_path": student_state_path,
                "tutor_support_path": tutor_support_path,
                "tutor_reveal_path": tutor_reveal_path,
                "student_ownership_path": student_ownership_path,
                "episode_transition_points": transition_points,
                "phase_segments": [],
                "related_kc": None,
                "episode_outcome": outcome,
                "evidence_summary": f"affect window with {len(tutor_turns_full)} tutor turns; outcome={outcome}",
                "assistant_turn": first,
                "prev_student": prev_student,
                "next_student": next_student,
            }
        )
        i += 1
    return episodes


def _extract_trajectory_episodes(
    assistant_turns: list[dict[str, Any]],
    student_turns: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Extract multi-turn struggle / success / repair / affect episodes."""
    if not assistant_turns:
        return {
            "struggle_episodes": [],
            "success_episodes": [],
            "repair_episodes": [],
            "affect_episodes": [],
            "student_turns": student_turns,
            "assistant_turns": assistant_turns,
        }

    ats = sorted(
        assistant_turns,
        key=lambda a: (
            int(a.get("message_index"))
            if isinstance(a.get("message_index"), int)
            else 0
        ),
    )
    sts = sorted(student_turns, key=lambda s: int(s.get("message_index") or 0))

    struggle_episodes = _extract_struggle_episodes(ats, sts)
    success_episodes = _extract_success_episodes(ats, sts)
    repair_episodes = _extract_repair_episodes(ats, sts)
    affect_episodes = _extract_affect_episodes(ats, sts)

    return {
        "struggle_episodes": struggle_episodes,
        "success_episodes": success_episodes,
        "repair_episodes": repair_episodes,
        "affect_episodes": affect_episodes,
        "student_turns": sts,
        "assistant_turns": ats,
    }


def _is_context_length_error(error: Exception) -> bool:
    msg = str(error).lower()
    return "maximum context length" in msg or "context length" in msg


def _context_length_reduction_factor(error: Exception) -> float:
    """
    Heuristically reduce prompt size based on error text like:
    "... maximum context length (131072 tokens) ... (around 137210 tokens) ..."
    """
    msg = str(error)
    match = re.search(
        r"maximum context length\s*\((\d+)\s*tokens\).*?around\s*(\d+)\s*tokens",
        msg,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        max_tokens = int(match.group(1))
        actual_tokens = int(match.group(2))
        if actual_tokens > 0:
            return max(0.1, min(0.95, (max_tokens / actual_tokens) * 0.98))
    return 0.8


def _truncate_lines_from_end(lines: list[str], max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if not lines:
        return ""
    total_chars = 0
    kept_reversed: list[str] = []
    for line in reversed(lines):
        line_len = len(line) + 1  # include newline
        if kept_reversed and total_chars + line_len > max_chars:
            break
        if not kept_reversed and line_len > max_chars:
            kept_reversed.append(line[-max_chars:])
            total_chars = len(kept_reversed[0])
            break
        kept_reversed.append(line)
        total_chars += line_len
    kept = list(reversed(kept_reversed))
    if len(kept) < len(lines):
        kept.insert(0, "[...TRUNCATED EARLIER MESSAGES...]")
    return "\n".join(kept)
