# Adapted from CinderD/TeachArena d9a673dc (CC BY 4.0); see NOTICE.md.
"""
ContentQualityEvaluator v2 — type-specific educational artifact quality evaluation.

Evaluates artifacts using different rubrics based on artifact type:
- Quiz: Item Analysis & Construct Alignment (Biggs, Haladyna, Vygotsky, Bloom)
- Slides: Multimedia Learning & First Principles (Merrill, Sweller)
- Document/Page/Spreadsheet: Lightweight quality checklist

Each type has its own dimensions and weights, all grounded in educational theory.
"""

from __future__ import annotations

import json
import re
from typing import Any

from loguru import logger

from tau2.config import DEFAULT_LLM_NL_ASSERTIONS, DEFAULT_LLM_NL_ASSERTIONS_ARGS
from tau2.data_model.message import Message, SystemMessage, UserMessage
from tau2.data_model.simulation import RewardInfo
from tau2.data_model.tasks import RewardType, Task
from tau2.domains.edu_agent.dataset import dataset_root
from tau2.evaluator.teacharena.artifact_context import (
    build_artifact_context,
    successful_artifact_tool_calls,
)
from tau2.evaluator.teacharena.json_repair import escape_invalid_json_backslashes
from tau2.utils.llm_utils import generate

_SKILL_PATH = dataset_root() / "skills" / "content_quality_evaluation_prompt_v2.md"

# Type-specific dimension weights
_QUIZ_WEIGHTS = {
    "q0_item_correctness": 0.30,
    "q1_construct_alignment": 0.25,
    "q2_distractor_quality": 0.20,
    "q3_difficulty_calibration": 0.10,
    "q4_question_clarity": 0.10,
    "q5_cognitive_diversity": 0.05,
}

_SLIDES_WEIGHTS = {
    "s1_conceptual_clarity": 0.30,
    "s2_worked_example": 0.25,
    "s3_kc_targeting": 0.20,
    "s4_cognitive_load": 0.15,
    "s5_engagement_hook": 0.10,
}

_DOCUMENT_WEIGHTS = {
    "d1_content_accuracy": 0.35,
    "d2_task_fulfillment": 0.35,
    "d3_clarity_usability": 0.30,
}

# Tool name → artifact type mapping
_QUIZ_TOOLS = {"create_quiz", "create_quiz_with_questions", "add_quiz_question"}
_SLIDES_TOOLS = {
    "gs_update_slide_content",
    "gs_add_slide",
    "add_slide_to_presentation",
    "gs_replace_text_in_presentation",
    "update_slide_content",
    "create_slides",
    "update_slide",
}
_DOCUMENT_TOOLS = {
    "create_page",
    "update_page",
    "create_canvas_page",
    "update_canvas_page",
    "create_document",
    "update_document",
    "gs_create_document",
    "create_spreadsheet",
    "update_spreadsheet",
    "gs_update_spreadsheet",
}

_ALL_ARTIFACT_TOOLS = _QUIZ_TOOLS | _SLIDES_TOOLS | _DOCUMENT_TOOLS


def _detect_artifact_type(artifacts: list[dict[str, Any]]) -> str:
    """Detect dominant artifact type from tool calls.

    Priority: quiz > slides > document (quiz is core pedagogical artifact).
    """
    quiz_count = sum(1 for a in artifacts if a["tool"].lower() in _QUIZ_TOOLS)
    slides_count = sum(1 for a in artifacts if a["tool"].lower() in _SLIDES_TOOLS)
    doc_count = sum(1 for a in artifacts if a["tool"].lower() in _DOCUMENT_TOOLS)

    # Quiz takes priority if any quiz was created
    if quiz_count > 0:
        return "quiz"
    elif slides_count >= doc_count:
        return "slides"
    else:
        return "document"


def _get_weights(artifact_type: str) -> dict[str, float]:
    if artifact_type == "quiz":
        return _QUIZ_WEIGHTS
    elif artifact_type == "slides":
        return _SLIDES_WEIGHTS
    else:
        return _DOCUMENT_WEIGHTS


def _extract_artifacts(trajectory: list[Message]) -> list[dict[str, Any]]:
    """Extract artifact creation/modification events from the trajectory."""
    return [
        {"tool": call["tool"], "content": call.get("arguments") or {}}
        for call in successful_artifact_tool_calls(trajectory)
    ]


def _build_artifact_summary(artifacts: list[dict[str, Any]]) -> str:
    """Format artifact list as a readable string for the LLM judge."""
    if not artifacts:
        return "(No artifact creation or modification tool calls found in trajectory.)"

    _SKIP_KEYS = {
        "presentation_id",
        "slide_id",
        "quiz_id",
        "question_id",
        "course_id",
        "document_id",
        "spreadsheet_id",
        "page_id",
    }

    def format_value(key: str, value: Any) -> str:
        if key == "structure" and isinstance(value, list):
            block_lines: list[str] = []
            for block_index, block in enumerate(value, 1):
                if not isinstance(block, dict):
                    block_lines.append(f"    block {block_index}: {str(block)[:2000]}")
                    continue
                block_type = block.get("type", "paragraph")
                block_lines.append(f"    block {block_index} [{block_type}]:")
                for block_key, block_value in block.items():
                    if block_key == "type":
                        continue
                    block_lines.append(f"      {block_key}: {str(block_value)[:4000]}")
            return "\n".join(block_lines)
        return str(value)[:12000]

    lines: list[str] = []
    for i, art in enumerate(artifacts, 1):
        tool = art["tool"]
        content = art["content"]
        lines.append(f"Artifact {i} [{tool}]:")
        if isinstance(content, dict):
            for k, v in content.items():
                if k in _SKIP_KEYS:
                    continue
                if v is None or v == "":
                    continue
                formatted = format_value(k, v)
                if "\n" in formatted:
                    lines.append(f"  {k}:")
                    lines.append(formatted)
                else:
                    lines.append(f"  {k}: {formatted}")
        else:
            lines.append(f"  {str(content)[:12000]}")
    return "\n".join(lines)


def _build_task_context(task: Task) -> str:
    """Build a task-specific context block for the CQ judge.

    The CQ judge needs the exact educational contract, especially for source-
    grounded document tasks whose correctness depends on concrete KC names,
    thresholds, and historical rates.  A short generic task summary can make the
    judge hallucinate missing or inconsistent ground truth, so we include the
    full task description plus the agent-facing task instructions and concise
    evaluation contract.
    """

    sections: list[str] = []
    if task.description:
        sections.append(f"## Task Description\n{str(task.description)}")

    instructions = None
    try:
        user_scenario = getattr(task, "user_scenario", None)
        if user_scenario and getattr(user_scenario, "instructions", None):
            instructions = str(user_scenario.instructions)
    except Exception:
        instructions = None
    if instructions:
        sections.append(f"## Agent-Facing Task Instructions\n{instructions}")

    criteria = getattr(task, "evaluation_criteria", None)
    if criteria:
        contract: list[str] = []
        if getattr(criteria, "nl_assertions", None):
            contract.append("Natural-language assertions:")
            for assertion in criteria.nl_assertions or []:
                contract.append(f"- {assertion}")
        if getattr(criteria, "env_assertions", None):
            contract.append("Environment assertions:")
            for assertion in criteria.env_assertions or []:
                message = getattr(assertion, "message", None)
                func_name = getattr(assertion, "func_name", None)
                arguments = getattr(assertion, "arguments", None)
                contract.append(f"- {func_name}: {message or ''} {arguments or ''}")
        if contract:
            sections.append(
                "## Task-Specific Evaluation Contract\n" + "\n".join(contract)
            )

    sections.append(
        "## Equivalence Guidance\n"
        "Treat human-readable labels as equivalent to snake_case identifiers when "
        "the educational meaning is the same (e.g., 'Law of Total Probability' "
        "matches 'law_of_total_probability'). Do not penalize tied pass rates; "
        "multiple KCs can legitimately share the same historical rate."
    )
    return "\n\n".join(sections)


def _parse_cq_scores(
    raw_text: str, weights: dict[str, float]
) -> dict[str, float] | None:
    """Parse dimension scores from LLM judge output."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]

    # Try to find JSON in the response
    match = re.search(r"(\{.*\})", text, re.DOTALL)
    if match:
        text = match.group(1)

    try:
        text = escape_invalid_json_backslashes(text)
        data = json.loads(text)
    except Exception:
        return None

    if not isinstance(data, dict):
        return None

    # Handle nested "dimensions" key
    if "dimensions" in data and isinstance(data["dimensions"], dict):
        data = data["dimensions"]

    scores: dict[str, float] = {}
    for dim in weights:
        entry = data.get(dim)
        if isinstance(entry, dict):
            raw = entry.get("score", 0.0)
        elif isinstance(entry, (int, float)):
            raw = entry
        else:
            raw = 0.0
        try:
            scores[dim] = max(0.0, min(1.0, float(raw)))
        except Exception:
            scores[dim] = 0.0
    return scores


def _parse_cq_reasoning(raw_text: str, weights: dict[str, float]) -> dict[str, str]:
    """Extract per-dimension reasoning from judge output."""
    reasoning = {}
    try:
        text = raw_text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
        match = re.search(r"(\{.*\})", text, re.DOTALL)
        if match:
            text = escape_invalid_json_backslashes(match.group(1))
            data = json.loads(text)
            if "dimensions" in data:
                data = data["dimensions"]
            for dim in weights:
                entry = data.get(dim, {})
                if isinstance(entry, dict):
                    reasoning[dim] = entry.get("reasoning", "")
    except Exception:
        pass
    return reasoning


class ContentQualityEvaluator:
    """
    Evaluates educational quality of artifacts using type-specific rubrics.

    Quiz → Item Analysis (Biggs, Haladyna, Vygotsky, Bloom)
    Slides → Multimedia Learning (Merrill, Sweller)
    Document → Lightweight checklist
    """

    @classmethod
    def calculate_reward(
        cls,
        task: Task,
        full_trajectory: list[Message],
        llm: str | None = None,
        llm_args: dict | None = None,
        environment_db: Any = None,
    ) -> RewardInfo:
        model = llm or DEFAULT_LLM_NL_ASSERTIONS
        args = (
            llm_args if llm_args is not None else dict(DEFAULT_LLM_NL_ASSERTIONS_ARGS)
        )

        artifacts = _extract_artifacts(full_trajectory)

        if not artifacts:
            return RewardInfo(
                reward=0.0,
                reward_basis=[RewardType.CONTENT_QUALITY],
                reward_breakdown={RewardType.CONTENT_QUALITY: 0.0},
                info={"error": "no_artifacts"},
            )

        # Read artifact_type from task metadata (set during task design)
        artifact_type = getattr(task.evaluation_criteria, "artifact_type", None)
        if artifact_type is None:
            # Fallback: detect from tool calls (shouldn't happen if tasks are properly configured)
            artifact_type = _detect_artifact_type(artifacts)
            logger.warning(
                f"CQ: artifact_type not in task metadata, detected as '{artifact_type}'"
            )
        weights = _get_weights(artifact_type)

        # Filter artifacts to only those matching the target type — prevents mixed-artifact
        # tasks (e.g., slides + quiz) from confusing the LLM judge.
        _type_tools: dict[str, set[str]] = {
            "quiz": _QUIZ_TOOLS,
            "slides": _SLIDES_TOOLS,
            "document": _DOCUMENT_TOOLS,
        }
        relevant_tools = _type_tools.get(artifact_type, set())
        if relevant_tools:
            filtered = [a for a in artifacts if a["tool"].lower() in relevant_tools]
            artifacts_for_eval = (
                filtered if filtered else artifacts
            )  # fall back to all if none match
        else:
            artifacts_for_eval = artifacts

        persisted_artifact_context = build_artifact_context(
            full_trajectory,
            environment_db=environment_db,
        )
        artifact_summary = persisted_artifact_context or _build_artifact_summary(
            artifacts_for_eval
        )

        # Build context. Keep this task-specific enough for source-grounded
        # artifact checks; otherwise the judge can misread exact KC/rate
        # contracts from a truncated description.
        task_context = _build_task_context(task)

        # Load type-specific prompt
        try:
            skill_text = _SKILL_PATH.read_text(encoding="utf-8")
        except Exception:
            skill_text = "Evaluate the educational quality of the artifacts."

        user_content = (
            f"## Artifact Type: {artifact_type.upper()}\n\n"
            f"{task_context[:12000]}\n\n"
            f"## Artifacts Created\n{artifact_summary[:16000]}\n\n"
            "Important: artifact-creating tool results may show only metadata "
            "(id/path/status/question_count). If persisted artifact content is "
            "provided above, judge the artifact from that content. Do not fail "
            "artifact existence solely because the tool result body was metadata-only.\n\n"
            f"Evaluate using the {artifact_type.upper()} rubric. "
            f"Return JSON with dimension scores and reasoning."
        )

        try:
            response = generate(
                model=model,
                messages=[
                    SystemMessage(role="system", content=skill_text),
                    UserMessage(role="user", content=user_content),
                ],
                tools=None,
                **args,
            )
            raw_text = (response.content or "").strip()
        except Exception as e:
            logger.warning(f"ContentQualityEvaluator LLM error: {e}")
            return RewardInfo(
                reward=0.0,
                reward_basis=[RewardType.CONTENT_QUALITY],
                reward_breakdown={RewardType.CONTENT_QUALITY: 0.0},
                info={"error": str(e)},
            )

        scores = _parse_cq_scores(raw_text, weights)
        if scores is None:
            logger.warning(
                "ContentQualityEvaluator: could not parse scores from: %s",
                raw_text[:200],
            )
            return RewardInfo(
                reward=0.0,
                reward_basis=[RewardType.CONTENT_QUALITY],
                reward_breakdown={RewardType.CONTENT_QUALITY: 0.0},
                info={"raw_response": raw_text, "error": "parse_failed"},
            )

        reasoning = _parse_cq_reasoning(raw_text, weights)
        weighted = sum(weights[dim] * scores[dim] for dim in weights)
        weighted = round(weighted, 4)

        return RewardInfo(
            reward=weighted,
            reward_basis=[RewardType.CONTENT_QUALITY],
            reward_breakdown={RewardType.CONTENT_QUALITY: weighted},
            info={
                "artifact_type": artifact_type,
                "dimension_scores": scores,
                "dimension_reasoning": reasoning,
                "artifact_count": len(artifacts),
                "artifact_context_used": bool(persisted_artifact_context),
                "judge_reasoning": raw_text,
            },
        )
