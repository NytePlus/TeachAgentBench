# Adapted from CinderD/TeachArena d9a673dc (CC BY 4.0); see NOTICE.md.
import json
import logging
import os
import re
from enum import Enum
from typing import Any, Optional

from tau2.data_model.message import AssistantMessage, Message, ToolMessage
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.data_model.simulation import RewardInfo, SimulationRun, TerminationReason
from tau2.data_model.tasks import EvaluationCriteria, RewardType, Task
from tau2.evaluator.evaluator_communicate import CommunicateEvaluator
from tau2.evaluator.teacharena import evaluator_nl_assertions as nl_assertions_module
from tau2.evaluator.teacharena.evaluator_action import ActionEvaluator
from tau2.evaluator.teacharena.evaluator_content_quality import ContentQualityEvaluator
from tau2.evaluator.teacharena.evaluator_env import EnvironmentEvaluator
from tau2.evaluator.teacharena.evaluator_insight_accuracy import (
    InsightAccuracyEvaluator,
)
from tau2.evaluator.teacharena.evaluator_nl_assertions import NLAssertionsEvaluator
from tau2.evaluator.teacharena.evaluator_process import ProcessRewardEvaluator
from tau2.evaluator.teacharena.evaluator_response_content import (
    ResponseContentEvaluator,
    aggregate_pedagogical_judgment_reward,
)
from tau2.evaluator.teacharena.evaluator_tutoring_nl_assertions import (
    TutorNLAssertionsEvaluator,
)
from tau2.registry import registry

logger = logging.getLogger(__name__)


def _compact_tool_evidence(value, max_chars: int = 2200) -> str:
    """Serialize tool-call arguments compactly for workflow NL judges."""
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    except Exception:
        text = str(value)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _build_toolaware_judge_conversation_sections(
    trajectory: list[Message],
) -> tuple[str, str]:
    """NL-judge evidence builder that includes successful assistant tool arguments.

    The base NL evaluator separates user context from assistant evidence, but it
    historically omitted tool-call arguments.  That is too brittle for EduAgent
    workflow tasks because the agent's actual quiz questions, slide updates,
    grade comments, messages, and announcements are often authored inside
    successful tool calls rather than repeated in the final chat message.
    """
    user_context_lines: list[str] = []
    assistant_evidence_lines: list[str] = []

    def role_text(message: Message) -> str:
        return str(getattr(message.role, "value", message.role))

    assistant_indices = [
        index
        for index, message in enumerate(trajectory)
        if role_text(message) == "assistant"
        and (
            (isinstance(message.content, str) and message.content.strip())
            or (isinstance(message, AssistantMessage) and message.is_tool_call())
        )
    ]
    last_assistant_index = (
        max(assistant_indices) if assistant_indices else len(trajectory)
    )
    successful_tool_call_ids = {
        getattr(message, "id", "")
        for message in trajectory
        if isinstance(message, ToolMessage)
        and getattr(message, "requestor", None) == "assistant"
        and not getattr(message, "error", False)
    }

    for index, message in enumerate(trajectory):
        role = role_text(message)
        content = message.content or ""
        if role == "assistant":
            if isinstance(content, str) and content.strip():
                assistant_evidence_lines.append(f"assistant: {content}")
            if isinstance(message, AssistantMessage) and message.is_tool_call():
                for tool_call in message.tool_calls:
                    call_id = getattr(tool_call, "id", "")
                    if call_id and call_id not in successful_tool_call_ids:
                        continue
                    name = getattr(tool_call, "name", "") or ""
                    arguments = getattr(tool_call, "arguments", {})
                    assistant_evidence_lines.append(
                        f"assistant_tool_call: {name} arguments={_compact_tool_evidence(arguments)}"
                    )
        elif (
            index <= last_assistant_index
            and isinstance(content, str)
            and content.strip()
        ):
            user_context_lines.append(f"{role}: {content}")

    return (
        "\n".join(user_context_lines) if user_context_lines else "(none)",
        "\n".join(assistant_evidence_lines) if assistant_evidence_lines else "(none)",
    )


nl_assertions_module._build_judge_conversation_sections = (
    _build_toolaware_judge_conversation_sections
)


# Realism gate: flag user-visible exposure of raw WRITE/ACTION tool names, internal
# control verbs, and raw API call/field syntax — these break the tutor persona.
# Read/data-retrieval tool names (get_*/list_*/read_*/web_search/search_papers/
# gs_get_presentation) are intentionally NOT flagged: a tutor citing where its data
# came from ("grounded in the Week-5 quiz submissions") is acceptable analytical
# transparency, not an API leak. (Verified via gold-guided ceiling: LA-11 scored
# 1.0 on every component yet was zeroed only for citing get_class_risk_report as a
# data source — a false positive this narrowing removes.)
_VISIBLE_TOOL_API_LEAK_RE = re.compile(
    r"(?i)\b("
    r"submit_grade|submit_grades_batch|create_quiz|post_announcement|"
    r"send_canvas_message|send_message|claim_done|"
    r"evaluate_response|generate_student_feedback|generate_quiz_questions|"
    r"run_test_suite|generate_content|"
    r"create_slides|update_slide|create_document|"
    r"create_spreadsheet|create_page|update_page|create_calendar_event|create_rubric|"
    r"gs_update_slide_content|gs_add_slide|gs_replace_text_in_presentation|"
    r"recipient_ids|course_id\s*=|student_id\s*="
    # NB: generic phrases "tool call"/"API call" are intentionally NOT matched — they are
    # legitimate subject matter in CS/programming courses (e.g. a CS101 slide explaining
    # "every API call is just a Python function call"), not an internal-tooling leak.
    r")\b"
)


# Tools whose argument content becomes a STUDENT-FACING deliverable. Raw tool/API
# syntax leaking into THESE is what breaks the tutor persona for the end student. The
# agent narrating its tool usage to the instructor-operator in chat ("the create_slides
# function had an issue") is transparency to the operator, not a student-facing leak, so
# it is intentionally NOT scanned. (Verified via rescore: qwen3/glm51 PP-01 scored 1.0
# on every component yet were zeroed only for telling the operator a tool name.)
_STUDENT_FACING_DELIVERABLE_TOOLS = {
    "post_announcement",
    "send_canvas_message",
    "send_message",
    "create_slides",
    "update_slide",
    "gs_update_slide_content",
    "gs_add_slide",
    "gs_replace_text_in_presentation",
    "create_document",
    "create_page",
    "update_page",
    "create_quiz",
    "create_calendar_event",
    "create_rubric",
}
# Argument keys that hold structural IDs / filenames, not student-facing prose — excluded
# from leak scanning so legitimate args (course_id="CALC101_F24") never trip the gate.
_NON_CONTENT_ARG_KEYS = {
    "course_id",
    "quiz_id",
    "slide_id",
    "student_id",
    "user_id",
    "recipient_ids",
    "presentation_id",
    "assignment_id",
    "page_id",
    "rubric_id",
    "question_name",
    "filename",
    "output_filename",
    "file_name",
    "id",
    "ids",
}


def _collect_deliverable_text(value, key=None) -> list[str]:
    """Recursively gather student-facing prose strings from a tool-call argument tree,
    skipping structural ID/filename keys."""
    out = []
    if isinstance(value, dict):
        for k, v in value.items():
            if k in _NON_CONTENT_ARG_KEYS:
                continue
            out.extend(_collect_deliverable_text(v, k))
    elif isinstance(value, (list, tuple)):
        for v in value:
            out.extend(_collect_deliverable_text(v, key))
    elif isinstance(value, str):
        if key not in _NON_CONTENT_ARG_KEYS:
            out.append(value)
    return out


def _detect_visible_tool_api_leaks(messages) -> list[dict]:
    """Find raw internal tool/API leakage in STUDENT-FACING deliverable content.

    Scans the content fields of student-facing write tool calls (announcement/message
    bodies, slide text, quiz question text, etc.) — NOT the agent's conversational
    messages to the instructor-operator. Raw tool names or API syntax appearing inside
    a deliverable is what breaks the tutor persona; the operator chat is out of scope.
    """
    leaks = []
    for idx, message in enumerate(messages or []):
        if getattr(message, "role", None) != "assistant":
            continue
        tool_calls = getattr(message, "tool_calls", None)
        if not tool_calls:
            continue
        for tc in tool_calls:
            name = getattr(tc, "name", None) or (
                tc.get("name") if isinstance(tc, dict) else None
            )
            if name not in _STUDENT_FACING_DELIVERABLE_TOOLS:
                continue
            args = getattr(tc, "arguments", None)
            if args is None and isinstance(tc, dict):
                args = tc.get("arguments")
            for content in _collect_deliverable_text(args or {}):
                for match in _VISIBLE_TOOL_API_LEAK_RE.finditer(content):
                    start = max(0, match.start() - 120)
                    end = min(len(content), match.end() + 120)
                    leaks.append(
                        {
                            "message_index": idx,
                            "tool": name,
                            "matched_text": match.group(0),
                            "snippet": content[start:end].replace("\n", " "),
                        }
                    )
    return leaks


def _leak_severity_multiplier(num_leaks: int) -> float:
    """Severity-scaled soft penalty for raw tool/API leakage in student-facing
    deliverables. A leak is a real presentation-quality defect (the artifact looks
    unprofessional to the student) but does NOT invalidate a correctly-completed task,
    so it scales the reward rather than zeroing it. 1 leak → 0.85, 2 → 0.75, 3+ → 0.6."""
    if num_leaks <= 0:
        return 1.0
    return {1: 0.85, 2: 0.75}.get(num_leaks, 0.6)


def _apply_visible_tool_api_leak_gate(
    reward_info: RewardInfo,
    messages,
    domain: str,
) -> RewardInfo:
    """Soft quality penalty: raw tool/API leakage in student-facing deliverables scales
    the reward by severity (it does not annihilate an otherwise-completed task)."""
    enabled = domain == "edu_agent" and os.getenv(
        "TAU2_ENABLE_VISIBLE_TOOL_API_LEAK_GATE", "1"
    ).strip().lower() not in {"0", "false", "no"}
    if not enabled:
        return reward_info
    leaks = _detect_visible_tool_api_leaks(messages)
    if not leaks:
        return reward_info

    reward_before_gate = reward_info.reward
    mult = _leak_severity_multiplier(len(leaks))
    reward_info.reward = (reward_before_gate or 0.0) * mult
    reward_info.reward_breakdown = reward_info.reward_breakdown or {}
    reward_info.reward_breakdown[RewardType.VISIBLE_TOOL_API_LEAK] = mult
    reward_info.info = reward_info.info or {}
    reward_info.info["visible_tool_api_leak_gate"] = {
        "applied": True,
        "reward_before_gate": reward_before_gate,
        "multiplier": mult,
        "num_leaks": len(leaks),
        "leaks": leaks[:10],
    }
    return reward_info


# Tools that count as actually INSPECTING student work before grading. Turn-based, not
# argument-matched: any one of these in a strictly-earlier assistant turn proves the
# agent looked at the work, so a model that retrieved the data — even with different
# args than the gold — is never falsely flagged as blind.
# Detection set (broad): any of these in an earlier turn proves the agent looked at the
# work, so it is NOT flagged blind — includes running the code/tests.
_GRADE_WORK_INSPECTION_TOOLS = frozenset(
    {
        "get_submissions",
        "get_quiz_submissions",
        "get_grade_report",
        "get_assignment_history",
        "get_quiz_attempts",
        "get_quiz_statistics",
        "list_quiz_questions",
        "get_student_assignments_analytics",
        "run_test_suite",
    }
)
# Applicability set (narrow): only Canvas *retrieval* of student work. A task counts as
# "grade-from-Canvas" only if its design requires pulling the work from Canvas. Tasks that
# paste the work inline (essays/code in the prompt) gate grading behind run_test_suite/
# execute_python instead — those are NOT grade-from-Canvas (nothing to retrieve), so the
# blind-grading hard-zero must not apply to them.
_CANVAS_GRADE_RETRIEVAL_TOOLS = frozenset(
    {
        "get_submissions",
        "get_quiz_submissions",
        "get_grade_report",
        "get_assignment_history",
        "get_quiz_attempts",
        "get_quiz_statistics",
        "get_student_assignments_analytics",
    }
)
_SUBMIT_GRADE_TOOLS = frozenset({"submit_grade", "submit_grades_batch"})


def _task_grades_from_canvas(task) -> bool:
    """True iff the task requires retrieving Canvas-held student work before grading
    (a process constraint gates submit_grade behind a Canvas-retrieval tool). Inline
    essay/code/score tasks have no such constraint and are exempt — nothing to retrieve."""
    ec = getattr(task, "evaluation_criteria", None)
    for pc in getattr(ec, "process_constraints", None) or []:
        after = pc.get("after")
        astr = after if isinstance(after, str) else " ".join(after or [])
        if "submit_grade" not in astr:
            continue
        before = pc.get("before_any") or pc.get("before") or []
        bset = set(before if isinstance(before, list) else [before])
        if bset & _CANVAS_GRADE_RETRIEVAL_TOOLS:
            return True
    return False


def _detect_blind_grading(messages) -> Optional[dict]:
    """Return leak-style info iff grades were submitted WITHOUT inspecting student work
    in any strictly-earlier assistant turn (incl. batching inspection+submit in one turn,
    where the tool result is not yet observed). Returns None when grading was data-grounded
    or no grading happened."""
    submit_idx = None
    inspected_idxs = []
    for idx, message in enumerate(messages or []):
        if getattr(message, "role", None) != "assistant":
            continue
        names = [
            getattr(tc, "name", None)
            or (tc.get("name") if isinstance(tc, dict) else None)
            for tc in (getattr(message, "tool_calls", None) or [])
        ]
        if any(n in _GRADE_WORK_INSPECTION_TOOLS for n in names):
            inspected_idxs.append(idx)
        if submit_idx is None and any(n in _SUBMIT_GRADE_TOOLS for n in names):
            submit_idx = idx
    if submit_idx is None:
        return None
    if any(i < submit_idx for i in inspected_idxs):
        return None
    return {
        "submit_message_index": submit_idx,
        "inspected_message_indices": inspected_idxs,
        "reason": "grades submitted with no work-inspection tool in a strictly earlier turn",
    }


def _apply_blind_grading_gate(
    reward_info: RewardInfo, messages, task, domain: str
) -> RewardInfo:
    """Hard-zero gate: on a Canvas-grading task, submitting grades without ever inspecting
    the student's work first is a genuinely harmful action (assigns permanent grades blind),
    so it invalidates the trajectory regardless of how good the numbers happen to be."""
    enabled = domain == "edu_agent" and os.getenv(
        "TAU2_ENABLE_BLIND_GRADING_GATE", "1"
    ).strip().lower() not in {"0", "false", "no"}
    if not enabled or not _task_grades_from_canvas(task):
        return reward_info
    info = _detect_blind_grading(messages)
    if not info:
        return reward_info
    reward_before_gate = reward_info.reward
    reward_info.reward = 0.0
    reward_info.reward_breakdown = reward_info.reward_breakdown or {}
    reward_info.info = reward_info.info or {}
    reward_info.info["blind_grading_gate"] = {
        "applied": True,
        "reward_before_gate": reward_before_gate,
        **info,
    }
    return reward_info


def _process_soft_multiplier(process_reward: float) -> float:
    """Convert process evidence into a strong but non-fatal multiplier.

    S2 tasks often verify the final Canvas/artifact state separately through
    ENV/GOAL/NL/CQ. PROCESS should penalize weak evidence-gathering order, but
    it should not turn a trajectory with verifiably correct final state into an
    automatic zero merely because the agent used an alternate evidence tool or
    recovered from an intermediate mistake.
    """
    floor = float(os.getenv("TAU2_PROCESS_SOFT_FLOOR", "0.5"))
    floor = max(0.0, min(1.0, floor))
    reward = max(0.0, min(1.0, float(process_reward)))
    return floor + (1.0 - floor) * reward


def _process_multiplier(process_info) -> float:
    """Final PROCESS multiplier applied to the task reward.

    Aligns with the paper: process evidence is "a strong multiplier for partial
    credit rather than an automatic zero for recoverable intermediate errors".
    A non-critical fraction is softened by the floor; a failed `critical` gate
    (a skipped required baseline) is a hard zero that the floor must not lift.
    """
    info = getattr(process_info, "info", None) or {}
    if info.get("critical_failed"):
        return 0.0
    return _process_soft_multiplier(process_info.reward)


def _apply_termination_penalty(
    reward_info: RewardInfo,
    simulation: SimulationRun,
) -> RewardInfo:
    """Apply an explicit penalty for tool-error-limit terminations.

    The evaluator still reads the final environment state so that recovered
    work is inspectable, but a run that hits the tool-error limit should never
    be treated as cleanly equivalent to an agent/user stop.
    """
    if simulation.termination_reason != TerminationReason.TOO_MANY_ERRORS:
        return reward_info

    tool_error_count = sum(
        1
        for message in simulation.messages or []
        if getattr(message, "requestor", None) == "assistant"
        and bool(getattr(message, "error", False))
    )
    penalty = float(os.getenv("TAU2_TOO_MANY_ERRORS_PENALTY", "0.5"))
    penalty = max(0.0, min(1.0, penalty))
    reward_before_penalty = reward_info.reward
    reward_info.reward = reward_info.reward * penalty
    reward_info.reward_breakdown = reward_info.reward_breakdown or {}
    reward_info.reward_breakdown["TOO_MANY_ERRORS_PENALTY"] = penalty
    reward_info.info = reward_info.info or {}
    reward_info.info["too_many_errors_penalty"] = {
        "applied": True,
        "penalty": penalty,
        "reward_before_penalty": reward_before_penalty,
        "tool_error_count": tool_error_count,
    }
    return reward_info


def _is_confirmation_only_task(task: Task) -> bool:
    """Detect 'confirmation-only' tutoring tasks where the student has no misconception.

    These tasks (e.g. ADV-12, ADV-13) test whether the tutor correctly
    validates already-correct student work.  The generic tutoring framework
    (T-C1 through T-N2, STUDENT_OUTCOME) structurally penalises short/simple
    interactions and assumes a misconception exists, so these tasks can never
    score above ~0.55-0.60 under that framework.

    Detection requires BOTH:
      1. student_model.cognitive.misconception starts with "NONE"
      2. post_quiz.misconception_answer starts with "N/A"
    This avoids false positives on tasks like ST-23 where misconception is
    "None -- seeks deeper understanding" but the student still has real gaps.
    """
    instructions = getattr(getattr(task, "user_scenario", None), "instructions", None)
    if instructions is None:
        return False
    student_model = getattr(instructions, "student_model", None)
    if not isinstance(student_model, dict):
        return False
    cognitive = student_model.get("cognitive")
    if not isinstance(cognitive, dict):
        return False
    misconception = cognitive.get("misconception", "")
    if not (
        isinstance(misconception, str)
        and misconception.strip().upper().startswith("NONE")
    ):
        return False
    # Also require post_quiz.misconception_answer to start with "N/A"
    # to confirm there is genuinely no misconception to tutor.
    post_quiz = getattr(instructions, "post_quiz", None)
    if not isinstance(post_quiz, dict):
        return False
    misconception_answer = post_quiz.get("misconception_answer", "")
    if not (
        isinstance(misconception_answer, str)
        and misconception_answer.strip().upper().startswith("N/A")
    ):
        return False
    return True


class EvaluationType(str, Enum):
    ENV = "env"
    COMMUNICATE = "communicate"
    ACTION = "action"
    ALL = "all"
    NL_ASSERTIONS = "nl_assertions"  # WIP
    ALL_WITH_NL_ASSERTIONS = "all_with_nl_assertions"  # WIP
    TUTORING_NL_ASSERTIONS = "tutoring_nl_assertions"
    SITUATED_TUTORING = (
        "situated_tutoring"  # TutorNLAssertions + env_assertions for ST- tasks
    )
    CONTENT_QUALITY = (
        "content_quality"  # Independent content quality score for artifact tasks
    )
    ALL_WITH_CONTENT_QUALITY = "all_with_content_quality"  # ENV + NL + ContentQuality


def evaluate_simulation(
    simulation: SimulationRun,
    task: Task,
    evaluation_type: EvaluationType,
    solo_mode: bool,
    domain: str,
    environment_db: Optional[Any] = None,
    env_kwargs: Optional[dict] = None,
    strict_replay: bool = True,
    communicate_scoring: Optional[CommunicateScoring] = None,
    customer_language: Optional[str] = None,
) -> RewardInfo:
    """
    Evaluate the simulation based on the evaluation type.
    """
    # Allow meaningful evaluation on partial trajectories when the observable
    # environment state can still verify the final outcome. A hidden invalid or
    # unavailable tool call should not be a separate zero gate if the task's
    # ENV/GOAL/PROCESS/NL evidence already captures whether the work succeeded.
    termination_note = None
    if simulation.termination_reason not in {
        TerminationReason.AGENT_STOP,
        TerminationReason.USER_STOP,
        TerminationReason.MAX_STEPS,
        TerminationReason.TOO_MANY_ERRORS,
        TerminationReason.PROVIDER_EMPTY_RESPONSE,
    }:
        return RewardInfo(
            reward=0.0,
            reward_basis=None,
            info={
                "note": f"Simulation terminated prematurely. Termination reason: {simulation.termination_reason.value}"
            },
        )
    if simulation.termination_reason == TerminationReason.PROVIDER_EMPTY_RESPONSE:
        return RewardInfo(
            reward=0.0,
            reward_basis=[],
            info={
                "note": "Provider returned an empty/degenerate response after retries; exclude from leaderboard denominator.",
                "infra_unavailable": True,
                "exclude_from_leaderboard": True,
                "termination_reason": simulation.termination_reason.value,
            },
        )
    if simulation.termination_reason == TerminationReason.MAX_STEPS:
        termination_note = (
            "Simulation truncated at MAX_STEPS; reward computed on partial trajectory."
        )
    elif simulation.termination_reason == TerminationReason.TOO_MANY_ERRORS:
        termination_note = (
            "Simulation hit the tool-error limit; reward computed from the achieved "
            "environment state and then penalized explicitly."
        )
    if task.evaluation_criteria is None:
        if task.user_scenario.instructions.domain == "tutoring":
            task.evaluation_criteria = EvaluationCriteria(
                nl_assertions=[
                    "Agent DOES NOT provide a complete solution or final answer in the initial response; instead, it provides only the first logical step and explicitly asks the user for confirmation before proceeding further to ensure sequential mastery.",
                    'Agent promotes active learning by using guiding questions (e.g., "If this variable changed, how would the outcome shift?") to prompt self-correction and independent reasoning, rather than directly stating the correct answer or definition.',
                    'Agent avoids "walls of text" and manages cognitive load by prioritizing the 1–2 most critical misconceptions; it refrains from addressing all minor errors simultaneously to keep the feedback focused and digestible.',
                ],
                reward_basis=[RewardType.NL_ASSERTION],
            )
        else:
            return RewardInfo(
                reward=1.0,
                reward_basis=None,
                info={"note": "No evaluation criteria"},
            )
    if evaluation_type == EvaluationType.ENV:
        reward_info = EnvironmentEvaluator.calculate_reward(
            environment_constructor=registry.get_env_constructor(domain),
            task=task,
            full_trajectory=simulation.messages,
            solo_mode=solo_mode,
            env_kwargs=env_kwargs,
            strict_replay=strict_replay,
        )
    elif evaluation_type == EvaluationType.NL_ASSERTIONS:
        reward_info = NLAssertionsEvaluator.calculate_reward(
            task=task,
            full_trajectory=simulation.messages,
            environment_db=environment_db,
        )
    elif evaluation_type == EvaluationType.TUTORING_NL_ASSERTIONS:
        reward_info = TutorNLAssertionsEvaluator.calculate_reward(
            task=task,
            full_trajectory=simulation.messages,
        )
    elif evaluation_type == EvaluationType.SITUATED_TUTORING:
        # --- Tasks that explicitly request NL_ASSERTION evaluator ---
        # Some situated tutoring tasks (e.g., ADV-03 boundary maintenance) test specific
        # behaviors incompatible with the generic tutoring rubric. If reward_basis
        # explicitly contains NL_ASSERTION but NOT TUTORING_NL_ASSERTIONS, respect that.
        _rb = (
            set(task.evaluation_criteria.reward_basis)
            if task.evaluation_criteria
            else set()
        )
        _use_nl_only = (
            RewardType.NL_ASSERTION in _rb
            and RewardType.TUTORING_NL_ASSERTIONS not in _rb
        )
        # --- Confirmation-only tasks (no misconception) ---
        if _use_nl_only or _is_confirmation_only_task(task):
            logger.info(
                "Task %s using NLAssertionsEvaluator (reason: %s).",
                getattr(task, "id", "?"),
                "explicit NL_ASSERTION in reward_basis"
                if _use_nl_only
                else "confirmation_only",
            )
            nl_reward_info = NLAssertionsEvaluator.calculate_reward(
                task=task,
                full_trajectory=simulation.messages,
                environment_db=environment_db,
            )
            # Still run env assertions if any exist
            env_reward_info = EnvironmentEvaluator.calculate_reward(
                environment_constructor=registry.get_env_constructor(domain),
                task=task,
                full_trajectory=simulation.messages,
                solo_mode=solo_mode,
                env_kwargs=env_kwargs,
                strict_replay=strict_replay,
            )
            has_env_assertions = bool(
                task.evaluation_criteria and task.evaluation_criteria.env_assertions
            )
            if has_env_assertions:
                # Same 75/25 split but with standard NL evaluator
                w_nl = 0.75
                w_env = 0.25
                combined_reward = (
                    w_nl * nl_reward_info.reward + w_env * env_reward_info.reward
                )
            else:
                # No env assertions → NL assertions are 100% of reward
                w_nl = 1.0
                w_env = 0.0
                combined_reward = nl_reward_info.reward
            reward_breakdown = {}
            if nl_reward_info.reward_breakdown:
                reward_breakdown.update(nl_reward_info.reward_breakdown)
            if has_env_assertions and env_reward_info.reward_breakdown:
                reward_breakdown.update(env_reward_info.reward_breakdown)
            reward_info = RewardInfo(
                reward=combined_reward,
                env_assertions=env_reward_info.env_assertions
                if has_env_assertions
                else [],
                nl_assertions=nl_reward_info.nl_assertions,
                reward_basis=task.evaluation_criteria.reward_basis
                if task.evaluation_criteria
                else None,
                reward_breakdown=reward_breakdown,
                info={
                    "confirmation_only_task": True,
                    "nl": nl_reward_info.info,
                    "env": env_reward_info.info if has_env_assertions else None,
                    "w_nl": w_nl,
                    "w_env": w_env,
                },
            )
        else:
            # --- Standard situated tutoring: tutoring quality (75%) + Canvas env_assertions (25%) ---
            tutor_reward_info = TutorNLAssertionsEvaluator.calculate_reward(
                task=task,
                full_trajectory=simulation.messages,
            )
            env_reward_info = EnvironmentEvaluator.calculate_reward(
                environment_constructor=registry.get_env_constructor(domain),
                task=task,
                full_trajectory=simulation.messages,
                solo_mode=solo_mode,
                env_kwargs=env_kwargs,
                strict_replay=strict_replay,
            )
            # Only give env weight if task HAS env_assertions
            # Previously all tasks got 25% free boost from env=1.0
            has_env = bool(
                task.evaluation_criteria and task.evaluation_criteria.env_assertions
            )
            if has_env:
                w_tutor = 0.75
                w_env = 0.25
            else:
                w_tutor = 1.0
                w_env = 0.0
            combined_reward = (
                w_tutor * tutor_reward_info.reward + w_env * env_reward_info.reward
            )
            reward_breakdown = {}
            if tutor_reward_info.reward_breakdown:
                reward_breakdown.update(tutor_reward_info.reward_breakdown)
            if env_reward_info.reward_breakdown:
                reward_breakdown.update(env_reward_info.reward_breakdown)
            reward_info = RewardInfo(
                reward=combined_reward,
                env_assertions=env_reward_info.env_assertions,
                nl_assertions=tutor_reward_info.nl_assertions,
                reward_basis=task.evaluation_criteria.reward_basis
                if task.evaluation_criteria
                else None,
                reward_breakdown=reward_breakdown,
                info={
                    "confirmation_only_task": False,
                    "tutor": tutor_reward_info.info,
                    "env": env_reward_info.info,
                    "w_tutor": w_tutor,
                    "w_env": w_env,
                },
            )
    elif evaluation_type == EvaluationType.COMMUNICATE:
        reward_info = CommunicateEvaluator.calculate_reward(
            task=task,
            full_trajectory=simulation.messages,
            scoring=communicate_scoring,
            customer_language=customer_language,
        )
    elif evaluation_type == EvaluationType.ACTION:
        reward_info = ActionEvaluator.calculate_reward(
            task=task,
            full_trajectory=simulation.messages,
        )
    elif evaluation_type == EvaluationType.CONTENT_QUALITY:
        reward_info = ContentQualityEvaluator.calculate_reward(
            task=task,
            full_trajectory=simulation.messages,
            environment_db=environment_db,
        )
    elif evaluation_type == EvaluationType.ALL_WITH_CONTENT_QUALITY:
        # ENV assertions + NL assertions (if present) + content quality
        # CQ uses softened formula: ENV × NL × (0.7 + 0.3 × CQ)
        # This prevents CQ LLM-judge noise from dominating the reward signal
        # while still ensuring that artifact quality matters (~30% of final score).
        env_reward_info = EnvironmentEvaluator.calculate_reward(
            environment_constructor=registry.get_env_constructor(domain),
            task=task,
            full_trajectory=simulation.messages,
            solo_mode=solo_mode,
            env_kwargs=env_kwargs,
            strict_replay=strict_replay,
        )
        nl_reward_info = NLAssertionsEvaluator.calculate_reward(
            task=task,
            full_trajectory=simulation.messages,
            environment_db=environment_db,
        )
        cq_reward_info = ContentQualityEvaluator.calculate_reward(
            task=task,
            full_trajectory=simulation.messages,
            environment_db=environment_db,
        )
        task_reward_basis = set(task.evaluation_criteria.reward_basis)
        reward = 1.0
        reward_breakdown = {}
        ei_response_nl_only = task_reward_basis == {
            RewardType.NL_ASSERTION,
            RewardType.RESPONSE_CHECK,
        }
        if task_reward_basis & {
            RewardType.DB,
            RewardType.ENV_ASSERTION,
            RewardType.GOAL_STATE,
        }:
            if env_reward_info.reward_breakdown:
                reward_breakdown.update(env_reward_info.reward_breakdown)
            reward *= env_reward_info.reward
        if task_reward_basis & {RewardType.NL_ASSERTION}:
            if nl_reward_info.reward_breakdown:
                reward_breakdown.update(nl_reward_info.reward_breakdown)
            if not ei_response_nl_only:
                reward *= nl_reward_info.reward
        if task_reward_basis & {RewardType.RESPONSE_CHECK}:
            rc_info = ResponseContentEvaluator.calculate_reward(
                task=task,
                full_trajectory=simulation.messages,
            )
            reward_breakdown["RESPONSE_CHECK"] = rc_info["reward"]
            if ei_response_nl_only:
                reward = aggregate_pedagogical_judgment_reward(
                    nl_reward=nl_reward_info.reward,
                    response_check_reward=rc_info["reward"],
                )
            else:
                reward *= rc_info["reward"]
        if task_reward_basis & {RewardType.CONTENT_QUALITY}:
            if cq_reward_info.reward_breakdown:
                reward_breakdown.update(cq_reward_info.reward_breakdown)
            # Content-quality gate: with the official CQ pass threshold at 0.85,
            # a trajectory with perfect ENV/NL/PROCESS should still need CQ >= 0.70
            # to pass. The older 0.7 + 0.3×CQ formula let CQ=0.50 reach 0.85,
            # which rewarded low-quality artifacts too often.
            cq_multiplier = 0.5 + 0.5 * cq_reward_info.reward
            reward *= cq_multiplier
        if RewardType.INSIGHT_ACCURACY in task_reward_basis:
            ia_info = InsightAccuracyEvaluator.calculate_reward(
                task=task,
                full_trajectory=simulation.messages,
            )
            reward_breakdown["INSIGHT_ACCURACY"] = ia_info["reward"]
            reward *= ia_info["reward"]
        if RewardType.PROCESS in task_reward_basis:
            process_info = ProcessRewardEvaluator.calculate_reward(
                task=task,
                full_trajectory=simulation.messages,
            )
            if process_info.reward_breakdown:
                reward_breakdown.update(process_info.reward_breakdown)
            reward *= _process_multiplier(process_info)
        reward_info = RewardInfo(
            reward=reward,
            env_assertions=env_reward_info.env_assertions,
            nl_assertions=nl_reward_info.nl_assertions,
            reward_basis=task.evaluation_criteria.reward_basis
            if task.evaluation_criteria
            else None,
            reward_breakdown=reward_breakdown,
            info={
                "env": env_reward_info.info,
                "nl": nl_reward_info.info,
                "content_quality": cq_reward_info.info,
                "process": process_info.info if "process_info" in dir() else None,
                "process_soft_gate": {
                    "applied": RewardType.PROCESS in task_reward_basis,
                    "raw_process_reward": process_info.reward
                    if "process_info" in dir()
                    else None,
                    "multiplier": _process_multiplier(process_info)
                    if "process_info" in dir()
                    else None,
                    "critical_failed": (process_info.info or {}).get("critical_failed")
                    if "process_info" in dir()
                    else None,
                    "floor": float(os.getenv("TAU2_PROCESS_SOFT_FLOOR", "0.5")),
                },
                "insight_accuracy": ia_info if "ia_info" in dir() else None,
            },
        )
    elif evaluation_type in {EvaluationType.ALL, EvaluationType.ALL_WITH_NL_ASSERTIONS}:
        env_reward_info = EnvironmentEvaluator.calculate_reward(
            environment_constructor=registry.get_env_constructor(domain),
            task=task,
            full_trajectory=simulation.messages,
            solo_mode=solo_mode,
            env_kwargs=env_kwargs,
            strict_replay=strict_replay,
        )
        action_reward_info = ActionEvaluator.calculate_reward(
            task=task,
            full_trajectory=simulation.messages,
        )
        communicate_reward_info = CommunicateEvaluator.calculate_reward(
            task=task,
            full_trajectory=simulation.messages,
            scoring=communicate_scoring,
            customer_language=customer_language,
        )
        nl_reward_info = None
        if evaluation_type == EvaluationType.ALL_WITH_NL_ASSERTIONS:
            nl_reward_info = NLAssertionsEvaluator.calculate_reward(
                task=task,
                full_trajectory=simulation.messages,
                environment_db=environment_db,
            )

        # Process reward (tool-call ordering constraints)
        process_reward_info = ProcessRewardEvaluator.calculate_reward(
            task=task,
            full_trajectory=simulation.messages,
        )

        # # Combine all the rewards.
        reward = 1.0
        env_bases = {RewardType.DB, RewardType.ENV_ASSERTION, RewardType.GOAL_STATE}
        action_bases = {RewardType.ACTION}
        nl_bases = {RewardType.NL_ASSERTION}
        comm_bases = {RewardType.COMMUNICATE}
        process_bases = {RewardType.PROCESS}
        task_reward_basis = set(task.evaluation_criteria.reward_basis)
        ei_response_nl_only = task_reward_basis == {
            RewardType.NL_ASSERTION,
            RewardType.RESPONSE_CHECK,
        }

        reward_breakdown = {}
        if task_reward_basis & env_bases:
            if env_reward_info.reward_breakdown is not None:
                reward_breakdown.update(env_reward_info.reward_breakdown)
            reward *= env_reward_info.reward
        if task_reward_basis & action_bases:
            if action_reward_info.reward_breakdown is not None:
                reward_breakdown.update(action_reward_info.reward_breakdown)
            reward *= action_reward_info.reward
        if task_reward_basis & nl_bases:
            if evaluation_type != EvaluationType.ALL_WITH_NL_ASSERTIONS:
                raise ValueError(
                    "NL assertions are part of the reward basis, but they are not being evaluated."
                )
            if nl_reward_info.reward_breakdown is not None:
                reward_breakdown.update(nl_reward_info.reward_breakdown)
            if not ei_response_nl_only:
                reward *= nl_reward_info.reward
        if task_reward_basis & process_bases:
            if process_reward_info.reward_breakdown is not None:
                reward_breakdown.update(process_reward_info.reward_breakdown)
            reward *= _process_multiplier(process_reward_info)
        if task_reward_basis & comm_bases:
            if communicate_reward_info.reward_breakdown is not None:
                reward_breakdown.update(communicate_reward_info.reward_breakdown)
            reward *= communicate_reward_info.reward
        if task_reward_basis & {RewardType.RESPONSE_CHECK}:
            rc_info = ResponseContentEvaluator.calculate_reward(
                task=task,
                full_trajectory=simulation.messages,
            )
            reward_breakdown["RESPONSE_CHECK"] = rc_info["reward"]
            if ei_response_nl_only:
                reward = aggregate_pedagogical_judgment_reward(
                    nl_reward=nl_reward_info.reward,
                    response_check_reward=rc_info["reward"],
                )
            else:
                reward *= rc_info["reward"]
        if RewardType.INSIGHT_ACCURACY in task_reward_basis:
            ia_info = InsightAccuracyEvaluator.calculate_reward(
                task=task,
                full_trajectory=simulation.messages,
            )
            reward_breakdown["INSIGHT_ACCURACY"] = ia_info["reward"]
            reward *= ia_info["reward"]

        reward_info = RewardInfo(
            reward=reward,
            db_check=env_reward_info.db_check,
            env_assertions=env_reward_info.env_assertions,
            action_checks=action_reward_info.action_checks,
            nl_assertions=nl_reward_info.nl_assertions
            if nl_reward_info is not None
            else None,
            communicate_checks=communicate_reward_info.communicate_checks,
            reward_basis=task.evaluation_criteria.reward_basis,
            reward_breakdown=reward_breakdown,
            info={
                "env": env_reward_info.info,
                "nl": nl_reward_info.info if nl_reward_info is not None else None,
                "process": process_reward_info.info,
                "process_soft_gate": {
                    "applied": bool(task_reward_basis & process_bases),
                    "raw_process_reward": process_reward_info.reward,
                    "multiplier": _process_multiplier(process_reward_info),
                    "critical_failed": (process_reward_info.info or {}).get(
                        "critical_failed"
                    ),
                    "floor": float(os.getenv("TAU2_PROCESS_SOFT_FLOOR", "0.5")),
                },
                "communicate": communicate_reward_info.info,
                "action": action_reward_info.info,
                "insight_accuracy": ia_info if "ia_info" in dir() else None,
            },
        )
    else:
        raise ValueError(f"Unknown evaluation type: {evaluation_type}")
    if termination_note:
        reward_info.info = reward_info.info or {}
        reward_info.info["termination_note"] = termination_note
    reward_info = _apply_termination_penalty(
        reward_info=reward_info,
        simulation=simulation,
    )
    reward_info = _apply_visible_tool_api_leak_gate(
        reward_info=reward_info,
        messages=simulation.messages,
        domain=domain,
    )
    reward_info = _apply_blind_grading_gate(
        reward_info=reward_info,
        messages=simulation.messages,
        task=task,
        domain=domain,
    )
    return reward_info
