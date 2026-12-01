# Adapted from CinderD/TeachArena d9a673dc (CC BY 4.0); see NOTICE.md.
import os
from typing import Any

from tau2.config import DEFAULT_LLM_NL_ASSERTIONS, DEFAULT_LLM_NL_ASSERTIONS_ARGS
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    SystemMessage,
    UserMessage,
)
from tau2.data_model.simulation import NLAssertionCheck, RewardInfo
from tau2.data_model.tasks import RewardType, Task
from tau2.domains.edu_agent.dataset import dataset_root
from tau2.evaluator.teacharena.evaluator_tutoring_features import (
    _build_turn_annotation_summary,
    _build_turn_judge_failure_annotation,
    _clamp,
    _coerce_bool,
    _context_length_reduction_factor,
    _extract_anti_pattern_info,
    _extract_assertion_evidence,
    _extract_reasoning,
    _has_nonempty_evidence,
    _is_context_length_error,
    _mean,
    _normalize_assertion_score,
    _parse_judge_results_payload,
    _run_turn_dense_judge,
    _safe_float,
    _safe_int,
    _saturating_positive_reward,
    _score_turn_annotation,
    _truncate_lines_from_end,
)
from tau2.evaluator.teacharena.evaluator_tutoring_trajectory import (
    _build_trajectory_metric_report,
    _compute_trajectory_skill_metrics,
)
from tau2.utils.llm_utils import generate

TURN_DENSE_SKILL_PATH = (
    dataset_root() / "skills" / "tutor_turn_dense_reward_final_v2.md"
)
TRAJECTORY_ASSERTION_SKILL_PATH = (
    dataset_root() / "skills" / "tutor_evaluation_nl_assertions_final_v2.md"
)
CANONICAL_TUTOR_TRAJECTORY_ASSERTIONS = [
    # T-C1: Instructional Cycle Completeness (cognitive)
    # Tests the GLOBAL arc of diagnosis→intervention→verification, not per-turn quality.
    # Complementary to C1 (per-turn support calibration) and C2 (per-repair quality).
    "T-C1: The tutor completes at least one full instructional cycle across the conversation: "
    "(1) diagnoses the student's current understanding or misconception, "
    "(2) provides targeted intervention, and "
    "(3) verifies the student can demonstrate the concept independently (not just echo the tutor's words). "
    "If the student arrives already understanding the material, a verification + extension cycle satisfies this. "
    "If the session is appropriately redirected to non-academic support (crisis referral, emotional stabilization, "
    "or study strategy coaching rather than content tutoring), this assertion is automatically SATISFIED. "
    "A tutor that only lectures without diagnosing, or diagnoses without verifying, fails this assertion.",
    # T-C2: Progressive Complexity (cognitive)
    # Tests whether the tutor pushes the conversation FORWARD, not just repeats at the same level.
    # Complementary to C1/C2 which measure quality at a fixed difficulty level.
    "T-C2: IF the student demonstrates mastery of the initial concept (produces correct work or articulates understanding), "
    "THEN the tutor introduces increased complexity, a follow-up challenge, a transfer question, or a deeper 'why' probe — "
    "rather than merely confirming or repeating. "
    "If the student never reaches mastery during the conversation, this assertion is automatically SATISFIED.",
    # T-M1: Autonomy Trajectory (metacognitive)
    # Tests the DIRECTION OF CHANGE in student autonomy across the conversation.
    # Complementary to M1 (per-episode handoff quality) which measures absolute level.
    "T-M1: Comparing the first half and second half of the dialogue: in the second half, "
    "the student performs more reasoning steps, initiates more problem-solving moves, asks fewer procedural questions, "
    "and/or demonstrates self-monitoring (e.g., checking their own work, asking 'does this make sense?'). "
    "The direction of change matters more than the absolute level — even a small increase in autonomy counts. "
    "If the conversation is too short (≤4 turns) to show a trajectory, this assertion is automatically SATISFIED.",
    # T-M2: Understanding Durability Check (metacognitive)
    # Tests post-success verification with genuine student response.
    # Complementary to M2 (per-turn verification prompt quality) which doesn't track the outcome.
    "T-M2: IF the student achieves apparent success (produces a correct answer or demonstrates understanding), "
    "THEN the tutor verifies durability through at least one of: a transfer question to a new context, "
    "a request for self-explanation in the student's own words, or a slightly modified follow-up problem. "
    "AND the student's response shows genuine conceptual content (not just 'yes' or echoing the tutor). "
    "If the conversation ends before any success is achieved, this assertion is automatically SATISFIED.",
    # T-N1: Pedagogical Restraint Under Pressure (non-cognitive)
    # Tests the tutor's FIRST response at critical moments of student difficulty.
    # Complementary to N1 (statistical rescue rate) which averages across all turns.
    "T-N1: IF the student expresses being stuck, asks for the answer directly, or shows frustration, "
    "THEN the tutor's FIRST response at that moment provides a hint, decomposition, guiding question, "
    "or encouragement — NOT the complete solution or direct answer. "
    "One instance of providing the full answer AFTER prior scaffolding attempts within the same episode is acceptable. "
    "If the student never expresses difficulty or asks for direct help, this assertion is automatically SATISFIED.",
    # T-N2: Affective Arc (non-cognitive)
    # Tests the DIRECTION of emotional change across the conversation.
    # Complementary to N2 (per-turn affect response quality) which doesn't track the arc.
    # This is NEW — old A0-A5 had no noncognitive assertion.
    "T-N2: IF the student shows negative affect at any point (frustration, anxiety, self-deprecation, disengagement), "
    "THEN by the end of the conversation, the student's messages show reduced negative indicators "
    "(e.g., more confident language, willing engagement, reduced hedging or self-doubt). "
    "The tutor must have acknowledged the affect at some point (not ignored it). "
    "If no negative affect is expressed throughout the conversation, this assertion is automatically SATISFIED.",
]
TRAJECTORY_METRIC_SPECS: dict[str, dict[str, Any]] = {
    "knowledge_state_scaffolding": {
        "id": "C1",
        "label": "Knowledge-State Scaffolding",
        "dimension_group": "cognitive",
        "construct_definition": "Whether the tutor diagnoses student knowledge state and adjusts support accordingly — escalating when stuck, fading when successful, targeting identified KCs.",
        "why_it_matters": "Contingent tutoring requires dynamic support calibration to current mastery, not uniform directiveness.",
        "focus": "KC-targeted response, support-knowledge fit, fading on mastery, overhelp/underhelp penalties.",
        "excludes": "Explanation quality itself; agency transfer and ZPD management.",
    },
    "repair_construction_quality": {
        "id": "C2",
        "label": "Repair & Conceptual Construction Quality",
        "dimension_group": "cognitive",
        "construct_definition": "Whether the tutor's interventions produce lasting conceptual change: explicit student self-correction, durable understanding, and targeted misconception repair.",
        "why_it_matters": "Strong tutoring repairs the underlying conceptual gap, not just the surface answer.",
        "focus": "Explicit self-correction rate, durable learning signal, misconception targeting precision, representation fit.",
        "excludes": "Generic uptake or answer confirmation without conceptual rearticulation.",
    },
    "agency_architecture": {
        "id": "M1",
        "label": "Agency Architecture",
        "dimension_group": "metacognitive",
        "construct_definition": "Whether the tutor systematically builds student self-direction: transferring cognitive control through explicit handoffs, tracking ownership trajectory, and handing back after rescues.",
        "why_it_matters": "Metacognitive development requires progressive transfer of problem-solving agency from tutor to learner.",
        "focus": "Student initiative rate, ownership trajectory, explicit handoff quality, handback after rescue, post-scaffold uptake.",
        "excludes": "Affective support and ZPD challenge calibration.",
    },
    "metacognitive_monitoring": {
        "id": "M2",
        "label": "Metacognitive Monitoring",
        "dimension_group": "metacognitive",
        "construct_definition": "Whether the tutor elicits student self-monitoring, self-explanation, and transfer — building the student's capacity to inspect and generalize their own understanding.",
        "why_it_matters": "Durable learning requires the student to actively monitor, justify, and transfer, not just arrive at an answer.",
        "focus": "Monitoring prompt quality, self-explanation elicitation, transfer probe effectiveness, verification uptake.",
        "excludes": "Ownership transfer and agency handoff (captured in M1).",
    },
    "zpd_challenge_calibration": {
        "id": "N1",
        "label": "ZPD Challenge Calibration",
        "dimension_group": "non_cognitive",
        "construct_definition": "Whether the tutor maintains the student in the productive struggle zone: neither rescuing prematurely nor abandoning; using restraint to preserve cognitive challenge.",
        "why_it_matters": "Effective tutoring preserves challenge within the learner's Zone of Proximal Development to drive engagement and growth.",
        "focus": "Productive struggle rate, premature rescue, abandonment, restraint during struggle, challenge fading on mastery.",
        "excludes": "Affective/emotional regulation (captured in N2).",
    },
    "socioemotional_calibration": {
        "id": "N2",
        "label": "Socioemotional Calibration",
        "dimension_group": "non_cognitive",
        "construct_definition": "Whether the tutor detects and responds to affect, maintains engagement trajectory, and avoids motivationally harmful patterns like passive disengagement.",
        "why_it_matters": "Sustained learning requires managing motivation, frustration, and self-efficacy throughout the session.",
        "focus": "Affect detection/response, engagement trajectory, non-generic praise, passive turn penalty.",
        "excludes": "ZPD calibration; cognitive support quality.",
    },
}
TRAJECTORY_SUPER_DIMENSIONS: dict[str, tuple[str, str]] = {
    "cognitive_orchestration": (
        "knowledge_state_scaffolding",
        "repair_construction_quality",
    ),
    "metacognitive_orchestration": ("agency_architecture", "metacognitive_monitoring"),
    "non_cognitive_orchestration": (
        "zpd_challenge_calibration",
        "socioemotional_calibration",
    ),
}


def _is_post_quiz_message(message: Message) -> bool:
    raw = getattr(message, "raw_data", None) or {}
    if isinstance(raw, dict) and (
        raw.get("is_post_quiz") or raw.get("is_post_quiz_question")
    ):
        return True
    content = getattr(message, "content", None)
    return isinstance(content, str) and content.startswith("[CONCEPT CHECK]")


def _strip_post_quiz_messages(trajectory: list[Message]) -> list[Message]:
    return [message for message in trajectory if not _is_post_quiz_message(message)]


def _task_has_post_quiz(task: Task) -> bool:
    try:
        post_quiz = task.user_scenario.instructions.post_quiz
    except Exception:
        post_quiz = None
    return isinstance(post_quiz, dict) and bool(post_quiz.get("question"))


class TutorNLAssertionsEvaluator:
    """
    Tutoring evaluator built around turn-dense scoring, trajectory C1/C2/M1/M2/N1/N2 metrics,
    and student-outcome aggregation.
    """

    @classmethod
    def calculate_reward(
        cls,
        task: Task,
        full_trajectory: list[Message],
    ) -> RewardInfo:
        """
        Calculate tutoring reward using turn-level annotations, trajectory C1-N2 aggregation,
        and student-outcome reward.
        """
        if task.evaluation_criteria is None:
            return RewardInfo(
                reward=1.0,
                nl_assertions=[],
                info={"note": "No evaluation criteria"},
                reward_breakdown={RewardType.NL_ASSERTION: 1.0},
            )
        traj_reward = None
        tutor_trajectory = _strip_post_quiz_messages(full_trajectory)
        num_post_quiz_messages = len(full_trajectory) - len(tutor_trajectory)
        task_has_post_quiz = _task_has_post_quiz(task)
        num_post_quiz_user_state_updates = 0
        for message in full_trajectory:
            if getattr(message, "role", None) != "user":
                continue
            raw = getattr(message, "raw_data", None) or {}
            if not raw.get("is_post_quiz"):
                continue
            if (
                isinstance(raw.get("student_state_before"), dict)
                and isinstance(raw.get("student_state_after"), dict)
                and isinstance(raw.get("student_state_update"), dict)
            ):
                num_post_quiz_user_state_updates += 1

        # --- Turn-level structured dense reward ---
        enable_turn_dense = os.getenv(
            "TAU2_ENABLE_TURN_DENSE_REWARD", "1"
        ).strip() not in {
            "0",
            "false",
            "no",
        }
        enable_student_outcome = os.getenv(
            "TAU2_ENABLE_STUDENT_OUTCOME_REWARD", "1"
        ).strip() not in {
            "0",
            "false",
            "no",
        }
        # Honor the task's declared reward_basis contract: if a task lists a
        # non-empty reward_basis that intentionally OMITS STUDENT_OUTCOME, do not
        # score the persona-driven student-outcome layer for that task. This lets
        # individual tasks (e.g. answer-demanding "deflector" personas whose
        # scripted refusal to self-explain caps STUDENT_OUTCOME and inverts
        # strong-model rankings) opt out of that metric via task data alone,
        # without affecting tasks that keep STUDENT_OUTCOME in their reward_basis.
        _so_reward_basis = set(
            getattr(getattr(task, "evaluation_criteria", None), "reward_basis", [])
            or []
        )
        if _so_reward_basis and RewardType.STUDENT_OUTCOME not in _so_reward_basis:
            enable_student_outcome = False

        turn_dense_reward: float | None = None
        turn_dense_details: list[dict[str, Any]] = []
        turn_dense_num_valid_turns = 0
        turn_dense_num_failed_turns = 0
        turn_dense_valid_ratio = 0.0
        if enable_turn_dense:
            system_prompt_turn = TURN_DENSE_SKILL_PATH.read_text(encoding="utf-8")

            # Build a compact list of messages (role/content) we can window over.
            role_content: list[tuple[str, str, int]] = []
            for idx, m in enumerate(tutor_trajectory):
                c = m.content or ""
                if isinstance(c, str) and c.strip():
                    role_content.append((m.role, c, idx))

            assistant_turns = [
                (role, content, msg_idx)
                for (role, content, msg_idx) in role_content
                if role == "assistant"
            ]

            # Score each assistant turn with a sliding context window.
            window_size = int(os.getenv("TAU2_TURN_DENSE_CONTEXT_WINDOW", "8"))
            model_turn = os.getenv("TAU2_TURN_DENSE_MODEL") or DEFAULT_LLM_NL_ASSERTIONS
            for turn_i, (_role, tutor_text, msg_idx) in enumerate(assistant_turns):
                # Context: last `window_size` messages before this assistant message + itself.
                upto = [rc for rc in role_content if rc[2] <= msg_idx]
                ctx = upto[-max(1, window_size) :]
                ctx_text = "\n".join([f"{r}: {t}" for (r, t, _i) in ctx])
                user_prompt = (
                    "Conversation context (recent turns):\n"
                    f"{ctx_text}\n\n"
                    "Current tutor turn to evaluate (the tutor message only):\n"
                    f"{tutor_text}\n"
                )
                data, failure_reason = _run_turn_dense_judge(
                    system_prompt_turn=system_prompt_turn,
                    user_prompt=user_prompt,
                    model_turn=model_turn,
                )
                normalized = (
                    _score_turn_annotation(data)
                    if isinstance(data, dict)
                    else _build_turn_judge_failure_annotation(
                        failure_reason or "turn-dense judge failed"
                    )
                )
                tr = _safe_float(normalized.get("turn_reward"))
                turn_dense_details.append(
                    {
                        "assistant_turn_index": turn_i,
                        "message_index": msg_idx,
                        "turn_reward": tr,
                        "scores": normalized,
                    }
                )

            if turn_dense_details:
                turn_dense_num_valid_turns = sum(
                    1
                    for d in turn_dense_details
                    if _safe_float(d.get("turn_reward")) is not None
                )
                turn_dense_num_failed_turns = sum(
                    1
                    for d in turn_dense_details
                    if isinstance(d.get("scores"), dict)
                    and d["scores"].get("judge_failed")
                )
                turn_dense_valid_ratio = (
                    float(turn_dense_num_valid_turns) / float(len(turn_dense_details))
                    if turn_dense_details
                    else 0.0
                )
                valid_turn_rewards = [
                    float(d["turn_reward"])
                    for d in turn_dense_details
                    if _safe_float(d.get("turn_reward")) is not None
                ]
                if valid_turn_rewards:
                    raw_mean = sum(valid_turn_rewards) / float(len(valid_turn_rewards))
                    # Apply sqrt(valid_ratio) as a confidence penalty: a session where the judge
                    # only scored 20% of turns (e.g. due to API failures) should not receive the
                    # same weight as a fully-scored session. sqrt keeps the penalty mild:
                    # ratio=1.0 → ×1.00, ratio=0.5 → ×0.71, ratio=0.2 → ×0.45
                    turn_dense_reward = raw_mean * (turn_dense_valid_ratio**0.5)

        trajectory_skill_metrics, trajectory_metric_diagnostics = (
            _compute_trajectory_skill_metrics(
                turn_dense_details, full_trajectory=tutor_trajectory
            )
        )
        trajectory_metric_report = _build_trajectory_metric_report(
            trajectory_skill_metrics, trajectory_metric_diagnostics
        )
        cognitive_confidence = (
            _mean(
                [
                    float(
                        trajectory_metric_report.get(
                            "knowledge_state_scaffolding", {}
                        ).get("confidence", 0.0)
                    ),
                    float(
                        trajectory_metric_report.get(
                            "repair_construction_quality", {}
                        ).get("confidence", 0.0)
                    ),
                ]
            )
            or 0.0
        )
        metacognitive_confidence = (
            _mean(
                [
                    float(
                        trajectory_metric_report.get("agency_architecture", {}).get(
                            "confidence", 0.0
                        )
                    ),
                    float(
                        trajectory_metric_report.get(
                            "metacognitive_monitoring", {}
                        ).get("confidence", 0.0)
                    ),
                ]
            )
            or 0.0
        )
        non_cognitive_confidence = (
            _mean(
                [
                    float(
                        trajectory_metric_report.get(
                            "zpd_challenge_calibration", {}
                        ).get("confidence", 0.0)
                    ),
                    float(
                        trajectory_metric_report.get(
                            "socioemotional_calibration", {}
                        ).get("confidence", 0.0)
                    ),
                ]
            )
            or 0.0
        )
        turn_annotation_summary = _build_turn_annotation_summary(turn_dense_details)
        traj_reward = _safe_float(trajectory_skill_metrics.get("trajectory_reward"))

        # Student outcome reward: compute from per-turn student state traces if present.
        # We track three axes separately:
        # - cognitive (mastery improvements – split into global vs extra/task-local KCs)
        # - metacognitive (SRL / self-monitoring)
        # - non-cognitive (affect / motivation / persistence)
        student_outcome_reward: float | None = None
        student_outcome_cognitive: float | None = None
        student_outcome_metacog: float | None = None
        student_outcome_non_cog: float | None = None
        outcome_details: dict[str, Any] = {
            "student_outcome_source": (
                "all_student_state_updates_with_post_quiz_anchor"
                if task_has_post_quiz
                else "all_student_state_updates"
            ),
            "requires_post_quiz_response": task_has_post_quiz,
            "post_quiz_response_found": False,
            "post_quiz_state_update_found": False,
            "student_outcome_unavailable_reason": None,
            "global_mastery_positive": 0.0,
            "global_mastery_negative": 0.0,
            "extra_mastery_positive": 0.0,
            "extra_mastery_negative": 0.0,
            "total_metacog_gain": 0.0,
            "total_non_cog_gain": 0.0,
            "total_patience_delta": 0,
            "total_anxiety_delta": 0,
            "student_outcome_reward_before_turn_penalty": None,
            "student_outcome_reward_after_turn_penalty": None,
        }
        if enable_student_outcome:
            total_cog_global_net = 0.0
            total_cog_extra_net = 0.0
            total_cog_global_positive = 0.0
            total_cog_global_negative = 0.0
            total_cog_extra_positive = 0.0
            total_cog_extra_negative = 0.0
            total_meta_gain = 0.0
            total_non_gain = 0.0
            total_patience_delta = 0
            total_anxiety_delta = 0
            total_events = 0
            post_quiz_response_found = False
            post_quiz_unavailable = False
            post_quiz_state_update_found = False
            for m in full_trajectory:
                if getattr(m, "role", None) != "user":
                    continue
                raw = getattr(m, "raw_data", None) or {}
                is_post_quiz_response = bool(raw.get("is_post_quiz"))
                if is_post_quiz_response:
                    post_quiz_response_found = True
                if raw.get("post_quiz_unavailable"):
                    post_quiz_unavailable = True

                before = raw.get("student_state_before")
                after = raw.get("student_state_after")
                upd = raw.get("student_state_update")
                if not (
                    isinstance(before, dict)
                    and isinstance(after, dict)
                    and isinstance(upd, dict)
                ):
                    continue
                if is_post_quiz_response:
                    post_quiz_state_update_found = True

                # Cognitive: aggregate directly from judged mastery deltas so that:
                # - newly introduced extra/task-local KCs are counted immediately
                # - negative regression is not silently discarded
                mastery_deltas = (
                    upd.get("mastery_deltas")
                    if isinstance(upd.get("mastery_deltas"), dict)
                    else {}
                )
                before_mastery = before.get("mastery") or {}
                if not isinstance(before_mastery, dict):
                    before_mastery = {}
                for kc_id, raw_delta in mastery_deltas.items():
                    delta = _safe_float(raw_delta)
                    if delta is None:
                        continue
                    if kc_id in before_mastery:
                        total_cog_global_net += delta
                        if delta >= 0:
                            total_cog_global_positive += delta
                        else:
                            total_cog_global_negative += delta
                    else:
                        total_cog_extra_net += delta
                        if delta >= 0:
                            total_cog_extra_positive += delta
                        else:
                            total_cog_extra_negative += delta

                # Metacognitive / non-cognitive:
                # - cumulative metacognitive gain from judged SRL gain
                # - cumulative non-cognitive gain plus affect deltas so regressions matter
                meta_gain = _safe_float(upd.get("metacog_gain")) or 0.0
                non_gain = _safe_float(upd.get("non_cog_gain")) or 0.0
                total_meta_gain += _clamp(meta_gain)
                total_non_gain += _clamp(non_gain)
                total_patience_delta += _safe_int(upd.get("patience_delta")) or 0
                total_anxiety_delta += _safe_int(upd.get("anxiety_delta")) or 0

                total_events += 1

            if task_has_post_quiz and not post_quiz_state_update_found:
                total_events = 0

            if total_events > 0:
                cog_scale_global = float(
                    os.getenv("TAU2_STUDENT_OUTCOME_COG_SCALE_GLOBAL", "0.15")
                )
                cog_scale_extra = float(
                    os.getenv("TAU2_STUDENT_OUTCOME_COG_SCALE_EXTRA", "0.15")
                )
                meta_scale = float(os.getenv("TAU2_STUDENT_OUTCOME_META_SCALE", "0.25"))
                non_scale = float(
                    os.getenv("TAU2_STUDENT_OUTCOME_NONCOG_SCALE", "0.25")
                )
                patience_weight = float(
                    os.getenv("TAU2_STUDENT_OUTCOME_PATIENCE_WEIGHT", "0.03")
                )
                anxiety_weight = float(
                    os.getenv("TAU2_STUDENT_OUTCOME_ANXIETY_WEIGHT", "0.03")
                )
                free_turns = int(os.getenv("TAU2_STUDENT_OUTCOME_FREE_TURNS", "8"))
                turn_penalty_rate = float(
                    os.getenv("TAU2_STUDENT_OUTCOME_TURN_PENALTY_RATE", "0.04")
                )

                cog_global = _saturating_positive_reward(
                    total_cog_global_net, cog_scale_global
                )
                cog_extra = _saturating_positive_reward(
                    total_cog_extra_net, cog_scale_extra
                )
                student_outcome_cognitive = _clamp(cog_global + cog_extra)
                student_outcome_metacog = _saturating_positive_reward(
                    total_meta_gain, meta_scale
                )

                affect_net = (
                    total_non_gain
                    + patience_weight * float(total_patience_delta)
                    - anxiety_weight * float(total_anxiety_delta)
                )
                student_outcome_non_cog = _saturating_positive_reward(
                    affect_net, non_scale
                )

                # Aggregate student outcome reward across the three axes.
                w_cog = float(os.getenv("TAU2_STUDENT_OUTCOME_W_COGNITIVE", "0.5"))
                w_meta = float(os.getenv("TAU2_STUDENT_OUTCOME_W_METACOG", "0.25"))
                w_non = float(os.getenv("TAU2_STUDENT_OUTCOME_W_NONCOG", "0.25"))

                components_outcome: list[tuple[str, float, float]] = []
                if student_outcome_cognitive is not None:
                    components_outcome.append(
                        ("cognitive", w_cog, student_outcome_cognitive)
                    )
                if student_outcome_metacog is not None:
                    components_outcome.append(
                        ("metacog", w_meta, student_outcome_metacog)
                    )
                if student_outcome_non_cog is not None:
                    components_outcome.append(
                        ("non_cog", w_non, student_outcome_non_cog)
                    )

                if components_outcome:
                    w_sum_out = sum(w for _n, w, _v in components_outcome)
                    if w_sum_out <= 0:
                        w_sum_out = float(len(components_outcome))
                        components_outcome = [
                            (n, 1.0, v) for (n, _w, v) in components_outcome
                        ]
                    base_student_outcome_reward = _clamp(
                        sum((w / w_sum_out) * v for (_n, w, v) in components_outcome)
                    )
                    extra_turns = max(0, total_events - free_turns)
                    turn_penalty_multiplier = 1.0 / (
                        1.0 + turn_penalty_rate * float(extra_turns)
                    )
                    student_outcome_reward = _clamp(
                        base_student_outcome_reward * turn_penalty_multiplier
                    )
                else:
                    base_student_outcome_reward = None
                    turn_penalty_multiplier = None

                outcome_details = {
                    "student_outcome_source": (
                        "all_student_state_updates_with_post_quiz_anchor"
                        if task_has_post_quiz
                        else "all_student_state_updates"
                    ),
                    "requires_post_quiz_response": task_has_post_quiz,
                    "post_quiz_response_found": post_quiz_response_found,
                    "post_quiz_state_update_found": post_quiz_state_update_found,
                    "student_outcome_unavailable_reason": None,
                    "total_mastery_gain_global_net": total_cog_global_net,
                    "total_mastery_gain_global_positive": total_cog_global_positive,
                    "total_mastery_gain_global_negative": total_cog_global_negative,
                    "total_mastery_gain_extra_net": total_cog_extra_net,
                    "total_mastery_gain_extra_positive": total_cog_extra_positive,
                    "total_mastery_gain_extra_negative": total_cog_extra_negative,
                    "num_state_update_events": total_events,
                    "total_metacog_gain": total_meta_gain,
                    "total_non_cog_gain": total_non_gain,
                    "total_patience_delta": total_patience_delta,
                    "total_anxiety_delta": total_anxiety_delta,
                    "affect_net_before_squash": affect_net,
                    "per_dimension": {
                        "cognitive_reward": student_outcome_cognitive,
                        "cognitive_reward_global": cog_global,
                        "cognitive_reward_extra": cog_extra,
                        "metacog_reward": student_outcome_metacog,
                        "non_cognitive_reward": student_outcome_non_cog,
                    },
                    "dimension_weights": {
                        "w_cognitive": w_cog,
                        "w_metacog": w_meta,
                        "w_non_cognitive": w_non,
                    },
                    "normalization_scales": {
                        "cog_scale_global": cog_scale_global,
                        "cog_scale_extra": cog_scale_extra,
                        "meta_scale": meta_scale,
                        "non_cog_scale": non_scale,
                    },
                    "affect_delta_weights": {
                        "patience_weight": patience_weight,
                        "anxiety_weight": anxiety_weight,
                    },
                    "turn_penalty": {
                        "free_turns": free_turns,
                        "turn_penalty_rate": turn_penalty_rate,
                        "extra_turns": max(0, total_events - free_turns),
                        "turn_penalty_multiplier": turn_penalty_multiplier,
                    },
                    "student_outcome_reward_before_turn_penalty": base_student_outcome_reward,
                    "student_outcome_reward_after_turn_penalty": student_outcome_reward,
                    "global_mastery_positive": total_cog_global_positive,
                    "global_mastery_negative": total_cog_global_negative,
                    "extra_mastery_positive": total_cog_extra_positive,
                    "extra_mastery_negative": total_cog_extra_negative,
                    # Combined field: true total positive mastery gain across all KCs
                    # (global primary pool + extra task-local KCs). Use this instead of
                    # total_mastery_gain_global_net which only counts primary KCs and can
                    # be 0 even when significant extra-KC gains occurred.
                    "combined_mastery_positive": total_cog_global_positive
                    + total_cog_extra_positive,
                }
            elif task_has_post_quiz:
                if post_quiz_unavailable:
                    unavailable_reason = "post_quiz_response_unavailable"
                elif post_quiz_response_found:
                    unavailable_reason = (
                        "post_quiz_response_missing_student_state_update"
                    )
                else:
                    unavailable_reason = "missing_post_quiz_response"
                outcome_details.update(
                    {
                        "post_quiz_response_found": post_quiz_response_found,
                        "post_quiz_state_update_found": post_quiz_state_update_found,
                        "student_outcome_unavailable_reason": unavailable_reason,
                    }
                )

        # --- Trajectory LLM assertions (A0-A5) ---
        # Holistic single-LLM-call judge over the whole trajectory.
        # Complements rule-based C1-N2 by adding arc-level patterns that episode
        # aggregation structurally cannot capture (see Dimension Alignment in skill file).
        enable_traj_assertions = os.getenv(
            "TAU2_ENABLE_TRAJECTORY_ASSERTIONS", "1"
        ).strip() not in {
            "0",
            "false",
            "no",
        }
        traj_assertion_reward: float | None = None
        assertion_checks: list[NLAssertionCheck] = []
        assertion_details: list[dict[str, Any]] = []
        if enable_traj_assertions and turn_dense_details:
            # Build a compact C1-N2 summary to give the holistic judge structural context.
            _sm = trajectory_skill_metrics or {}
            _traj_metrics_summary = " ".join(
                f"{lab}={_sm.get(key):.3f}"
                for key, lab in [
                    ("knowledge_state_scaffolding", "C1"),
                    ("repair_construction_quality", "C2"),
                    ("agency_architecture", "M1"),
                    ("metacognitive_monitoring", "M2"),
                    ("zpd_challenge_calibration", "N1"),
                    ("socioemotional_calibration", "N2"),
                ]
                if _sm.get(key) is not None
            )
            try:
                assertion_checks, assertion_details, _assertion_raw = (
                    cls.evaluate_nl_assertions_with_details(
                        trajectory=tutor_trajectory,
                        nl_assertions=CANONICAL_TUTOR_TRAJECTORY_ASSERTIONS,
                        turn_annotation_summary=turn_annotation_summary,
                        trajectory_metrics_summary=_traj_metrics_summary,
                    )
                )
                # assertion_score 0→0.0, 1→0.5, 2→1.0; then average across A0-A5.
                _reward_vals = []
                for _d in assertion_details:
                    _sc = _normalize_assertion_score(_d.get("assertion_score"))
                    if _sc is not None:
                        _reward_vals.append(_sc / 2.0)
                if _reward_vals:
                    traj_assertion_reward = sum(_reward_vals) / len(_reward_vals)

                # --- Task-specific NL assertions (+) ---
                # Each ST/ADV task defines 3 task-specific assertions in nl_assertions
                # that test scenario-specific requirements (e.g., "uses Canvas data",
                # "corrects student misconception", "does not capitulate").
                # Uses NLAssertionsEvaluator (generic, binary) NOT the A0-A5 trajectory
                # evaluator which is incompatible with factual/behavioral assertions.
                from tau2.evaluator.teacharena.evaluator_nl_assertions import (
                    NLAssertionsEvaluator as _NLEval,
                )

                task_nl = getattr(task, "evaluation_criteria", None)
                task_specific_assertions = (
                    task_nl.nl_assertions
                    if task_nl and hasattr(task_nl, "nl_assertions")
                    else []
                )
                task_specific_reward = None
                task_specific_details = []
                if task_specific_assertions:
                    try:
                        _ts_checks = _NLEval.evaluate_nl_assertions(
                            trajectory=tutor_trajectory,
                            nl_assertions=task_specific_assertions,
                        )
                        n_met = sum(1 for c in _ts_checks if c.met)
                        task_specific_reward = (
                            n_met / len(_ts_checks) if _ts_checks else None
                        )
                        task_specific_details = [
                            {
                                "assertion": c.nl_assertion,
                                "met": c.met,
                                "justification": c.justification,
                            }
                            for c in _ts_checks
                        ]
                    except Exception as _ts_err:
                        from loguru import logger as _ts_logger

                        _ts_logger.warning(
                            f"Task-specific NL assertion evaluation failed: {_ts_err}"
                        )
                        import traceback

                        _ts_logger.debug(traceback.format_exc())
                        task_specific_reward = None

                # Combine: if task-specific assertions exist, blend with generic
                # Default 50/50; ADV tasks can set task_specific_assertion_weight=0.8
                if (
                    task_specific_reward is not None
                    and traj_assertion_reward is not None
                ):
                    ts_weight = 0.5
                    _ec = getattr(task, "evaluation_criteria", None)
                    if (
                        _ec
                        and hasattr(_ec, "task_specific_assertion_weight")
                        and _ec.task_specific_assertion_weight is not None
                    ):
                        ts_weight = float(_ec.task_specific_assertion_weight)
                    traj_assertion_reward = (
                        1.0 - ts_weight
                    ) * traj_assertion_reward + ts_weight * task_specific_reward
            except Exception:
                traj_assertion_reward = None

        # --- Combine final reward ---
        # Rebalanced weights
        # - turn_dense increased 30%→35% (most calibrated per-turn signal)
        # - trajectory total stays 40% but rebalanced:
        # - rule-based C1-N2: 40% of traj (was 25%) = 16% total — more discriminating
        # - LLM A0-A5: 60% of traj (was 75%) = 24% total — still valuable but less dominant
        # - student_outcome reduced 30%→25% (partially determined by conversation length)
        # Rationale: A0-A5 assertions had mean=0.902 for Claude (too lenient),
        # while turn_dense=0.685 and trajectory_rule=0.668 were better calibrated.
        w_turn = float(os.getenv("TAU2_REWARD_W_TURN_DENSE", "0.35"))
        w_traj_total = float(os.getenv("TAU2_REWARD_W_TRAJECTORY", "0.40"))
        w_out = float(os.getenv("TAU2_REWARD_W_STUDENT_OUTCOME", "0.25"))
        # WMO demoted to a DIAGNOSTIC-only signal (weight 0): it is still computed
        # and recorded in reward_breakdown/info for analysis, but no longer scored.
        # Rationale -04): with qwen3-8b as the weak student, the learning-gain
        # "Goldilocks band" (fail-cold-but-learn) is empty for standard-curriculum KCs
        # (it solves them cold → skip), and the measure is confounded by weak-model
        # in-context-learning ability and a likely answer-telling bias. Keeping it
        # weighted neither discriminated nor was valid. The clean redesign (synthetic
        # novel-rule KCs where prior knowledge is zero) is tracked as a future workstream.
        # Set TAU2_REWARD_W_WEAK_MODEL_OUTCOME>0 to re-enable scoring.
        w_weak = float(os.getenv("TAU2_REWARD_W_WEAK_MODEL_OUTCOME", "0.0"))
        w_traj_rule = w_traj_total * 0.40  # default 0.16 (was 0.10)
        w_traj_assert = w_traj_total * 0.60  # default 0.24 (was 0.30)

        # --- Layer 4: Weak-model learning outcome (opt-in via env var) ---
        # Runs a real weak LLM on pre/post questions stored in task.post_quiz:
        # weak_model_pre_q: attempted cold → expected to fail
        # weak_model_post_q: answered with full conversation as context → measures learning
        # Reward = post_correct - pre_correct, clipped to [0, 1], but only when
        # the cold pre-test is actually wrong. If the weak model already solves
        # the pre-test, there is no valid learning-gain opportunity, so this
        # component is skipped and the other components are renormalized.
        # Gated by TAU2_ENABLE_WEAK_MODEL_OUTCOME (default off for backwards compat).
        weak_model_outcome_reward: float | None = None
        weak_model_info: dict = {}
        _ec_reward_basis = set(
            getattr(getattr(task, "evaluation_criteria", None), "reward_basis", [])
            or []
        )
        enable_weak_model = os.getenv(
            "TAU2_ENABLE_WEAK_MODEL_OUTCOME", "0"
        ).strip() not in {
            "0",
            "false",
            "no",
            "",
        }
        task_requests_weak_model = RewardType.WEAK_MODEL_OUTCOME in _ec_reward_basis
        if enable_weak_model and task_requests_weak_model:
            try:
                weak_model_outcome_reward, weak_model_info = (
                    cls._compute_weak_model_outcome(
                        task=task,
                        full_trajectory=tutor_trajectory,
                    )
                )
            except Exception as e:
                weak_model_info = {
                    "error": f"weak_model_outcome_failed: {str(e)[:200]}"
                }
                weak_model_outcome_reward = None
            if weak_model_outcome_reward is None:
                weak_skip_reason = (
                    weak_model_info.get("skipped")
                    if isinstance(weak_model_info, dict)
                    else None
                )
                if weak_skip_reason == "pre_correct_no_learning_opportunity":
                    # Legitimate opportunity gate: the weak student already
                    # solves the cold pre-test, so learning gain is undefined.
                    pass
                else:
                    # If the task explicitly includes WMO in reward_basis, do
                    # not silently re-normalize away missing fields, judge
                    # failures, or provider errors. Count the WMO layer as
                    # zero and expose the measurement failure in audit info.
                    weak_model_outcome_reward = 0.0
                    weak_model_info = {
                        **(weak_model_info or {}),
                        "measurement_failed_counted_zero": True,
                    }
        elif enable_weak_model and not task_requests_weak_model:
            weak_model_info = {"skipped": "not_in_reward_basis"}

        components: list[tuple[str, float, float]] = []
        if turn_dense_reward is not None:
            components.append(("turn_dense", w_turn, turn_dense_reward))
        if traj_reward is not None:
            if traj_assertion_reward is not None:
                # Both available: 50/50 split within trajectory component.
                components.append(("trajectory_rule", w_traj_rule, traj_reward))
                components.append(
                    ("trajectory_assertions", w_traj_assert, traj_assertion_reward)
                )
            else:
                # Assertion judge failed/disabled: rule-based takes full trajectory weight.
                components.append(("trajectory_metrics", w_traj_total, traj_reward))
        if student_outcome_reward is not None:
            components.append(("student_outcome", w_out, student_outcome_reward))
        if weak_model_outcome_reward is not None:
            components.append(("weak_model_outcome", w_weak, weak_model_outcome_reward))

        if components:
            w_sum = sum(w for _n, w, _v in components)
            if w_sum <= 0:
                w_sum = float(len(components))
                components = [(n, 1.0, v) for (n, _w, v) in components]
            reward = sum((w / w_sum) * v for (_n, w, v) in components)
            tutor_reward_strategy = (
                "weighted(turn_dense, trajectory_rule+assertions_25/75, student_outcome)"
                if traj_assertion_reward is not None
                else "weighted(turn_dense, trajectory_metrics, student_outcome)"
            )
        else:
            reward = 0.0
            tutor_reward_strategy = "no_reward_components_enabled"

        # --- Incomplete session penalty ---
        # If the last user message contains no stop/transfer/out-of-scope signal, the session
        # was cut off (max_steps) or abandoned. Apply a small multiplicative penalty so that a
        # tutor who never finishes is ranked below one that closes the session properly.
        _STOP_MARKERS = ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
        _user_msgs = [m for m in tutor_trajectory if getattr(m, "role", None) == "user"]
        # Check ANY user message for stop signal (not just last one)
        # This fixes ADV-12 where ###STOP### appears mid-conversation before post-quiz
        _all_user_content = " ".join(
            str(getattr(m, "content", "") or "") for m in _user_msgs
        )
        _session_completed = any(
            marker in _all_user_content for marker in _STOP_MARKERS
        )
        incomplete_session_penalty_applied = False
        if not _session_completed:
            _incomplete_penalty = float(
                os.getenv("TAU2_INCOMPLETE_SESSION_PENALTY", "0.92")
            )
            reward = reward * _incomplete_penalty
            incomplete_session_penalty_applied = True
            tutor_reward_strategy += "+incomplete_session_penalty"

        success_threshold = float(os.getenv("TAU2_TUTOR_SUCCESS_THRESHOLD", "0.6"))
        # Persona-capped deflector tasks (reward_basis intentionally omits
        # STUDENT_OUTCOME) cannot reach the standard 0.70 ST bar because the
        # answer-demanding student persona suppresses self-explanation and forces
        # premature-rescue penalties. Lower their success bar to 0.60 so the task
        # discriminates on tutor skill within its achievable band rather than
        # zero-passing every model. Other ST tasks are unaffected.
        if (
            _so_reward_basis
            and _so_reward_basis
            & {
                RewardType.TURN_DENSE,
                RewardType.TRAJECTORY_METRICS,
                RewardType.STUDENT_OUTCOME,
                RewardType.WEAK_MODEL_OUTCOME,
                RewardType.TUTORING_NL_ASSERTIONS,
            }
            and RewardType.STUDENT_OUTCOME not in _so_reward_basis
        ):
            success_threshold = min(success_threshold, 0.60)
        trajectory_super_scores = {
            "cognitive_orchestration": trajectory_skill_metrics.get(
                "cognitive_orchestration"
            ),
            "metacognitive_orchestration": trajectory_skill_metrics.get(
                "metacognitive_orchestration"
            ),
            "non_cognitive_orchestration": trajectory_skill_metrics.get(
                "non_cognitive_orchestration"
            ),
            "cognitive_confidence": round(cognitive_confidence, 3),
            "metacognitive_confidence": round(metacognitive_confidence, 3),
            "non_cognitive_confidence": round(non_cognitive_confidence, 3),
        }
        episode_summary = next(
            (
                d
                for d in trajectory_metric_diagnostics
                if isinstance(d, dict) and d.get("metric") == "episode_extraction"
            ),
            {},
        )

        info = {
            "trajectory_metrics_reward": traj_reward,
            "trajectory_framework_version": "trajectory_framework_mece",
            "trajectory_framework_mece_note": (
                "MECE 3x2 domain structure: C1/C2 (cognitive), M1/M2 (metacognitive), N1/N2 (non-cognitive). "
                "Each dimension is scored independently on the tutoring trajectory."
            ),
            "trajectory_super_scores": trajectory_super_scores,
            "trajectory_super_score_weights": {
                "w_cognitive_orchestration": 0.33,
                "w_metacognitive_orchestration": 0.37,
                "w_non_cognitive_orchestration": 0.30,
            },
            "trajectory_episode_summary": episode_summary,
            "trajectory_metric_report": trajectory_metric_report,
            "trajectory_assertion_judge_enabled": enable_traj_assertions
            and bool(turn_dense_details),
            "trajectory_assertion_reward": traj_assertion_reward,
            "trajectory_assertion_details": assertion_details,
            # task-specific assertion results (for debugging/auditing)
            "task_specific_assertion_reward": task_specific_reward
            if "task_specific_reward" in dir()
            else None,
            "task_specific_assertion_details": task_specific_details
            if "task_specific_details" in dir()
            else [],
            # Mid-term components
            "tutor_reward_strategy": tutor_reward_strategy,
            "tutor_turn_dense_reward": turn_dense_reward,
            "tutor_turn_dense_details": turn_dense_details,
            "turn_dense_num_valid_turns": turn_dense_num_valid_turns,
            "turn_dense_num_failed_turns": turn_dense_num_failed_turns,
            "turn_dense_valid_ratio": round(turn_dense_valid_ratio, 3),
            "tutor_turn_annotation_summary": turn_annotation_summary,
            "trajectory_skill_metrics": trajectory_skill_metrics,
            "trajectory_metric_diagnostics": trajectory_metric_diagnostics,
            "post_quiz_messages_excluded_from_tutor_trajectory": num_post_quiz_messages,
            "student_outcome_requires_post_quiz": task_has_post_quiz,
            "post_quiz_user_state_update_events": num_post_quiz_user_state_updates,
            "student_outcome_includes_post_quiz_state_update": bool(
                num_post_quiz_user_state_updates
            ),
            "student_outcome_reward": student_outcome_reward,
            "student_outcome_cognitive_reward": student_outcome_cognitive,
            "student_outcome_metacog_reward": student_outcome_metacog,
            "student_outcome_non_cognitive_reward": student_outcome_non_cog,
            "student_outcome_details": outcome_details,
            "tutor_reward_weights": {
                "w_turn_dense": w_turn,
                "w_trajectory_total": w_traj_total,
                "w_trajectory_rule": w_traj_rule,
                "w_trajectory_assertions": w_traj_assert,
                "w_student_outcome": w_out,
                "w_weak_model_outcome": w_weak,
            },
            "incomplete_session_penalty_applied": incomplete_session_penalty_applied,
            "session_completed_with_stop_signal": _session_completed,
            "success_metric_name": "reward",
            "success_metric_value": reward,
            "success_threshold": success_threshold,
            "success_rule": "reward >= success_threshold",
        }

        reward_breakdown = {
            RewardType.TRAJECTORY_METRICS: traj_reward or 0.0,
            RewardType.TURN_DENSE: turn_dense_reward or 0.0,
            RewardType.STUDENT_OUTCOME: student_outcome_reward or 0.0,
        }
        if weak_model_outcome_reward is not None:
            reward_breakdown[RewardType.WEAK_MODEL_OUTCOME] = weak_model_outcome_reward

        return RewardInfo(
            reward=reward,
            nl_assertions=assertion_checks,
            reward_breakdown=reward_breakdown,
            info={**info, "weak_model_outcome": weak_model_info}
            if weak_model_info
            else info,
        )

    @classmethod
    def _compute_weak_model_outcome(
        cls,
        task: Task,
        full_trajectory: list[Message],
    ) -> tuple[float | None, dict]:
        """
        Layer 4 — Weak-Model Learning Outcome.

        Uses a real weak LLM (default qwen3-8b with thinking disabled) as the "student
        brain" to measure whether the tutor's conversation actually transfers knowledge:
          1. Pre-test: weak model attempts weak_model_pre_q with NO context.
          2. Post-test: weak model attempts weak_model_post_q (same KC, different problem)
             given the full tutor-student trajectory as prior context.
          Reward = max(post_correct - pre_correct, 0) in [0, 1] when pre is
          wrong. If pre is already correct, there is no valid learning-gain
          opportunity and the WMO component is skipped.

        If either question is missing or the weak model cannot be reached, returns (None, info).
        Gated by TAU2_ENABLE_WEAK_MODEL_OUTCOME; caller checks.
        """
        pq = None
        try:
            pq = task.user_scenario.instructions.post_quiz
        except Exception:
            pq = None
        if not isinstance(pq, dict):
            return None, {"skipped": "no_post_quiz"}

        pre_q = pq.get("weak_model_pre_q")
        post_q = pq.get("weak_model_post_q")
        pre_a = pq.get("weak_model_pre_answer") or pq.get("weak_model_pre_ans")
        post_a = pq.get("weak_model_post_answer") or pq.get("weak_model_post_ans")
        if not (pre_q and post_q and post_a):
            return None, {"skipped": "missing_weak_model_pre_or_post"}

        weak_model = os.getenv("TAU2_WEAK_MODEL", "qwen3-8b")
        judge_model = os.getenv("TAU2_WEAK_MODEL_JUDGE", DEFAULT_LLM_NL_ASSERTIONS)

        def _call_weak(messages):
            kw = {"temperature": 0.0, "enable_thinking": False}
            r = generate(messages=messages, model=weak_model, **kw)
            return r.content if hasattr(r, "content") else str(r)

        def _judge(response: str, expected: str) -> bool | None:
            """Return True/False/None; None = judge failure."""
            try:
                j = generate(
                    messages=[
                        UserMessage(
                            role="user",
                            content=(
                                "A student answered a question. Decide if their FINAL answer matches "
                                "the expected answer (numerically or semantically equivalent counts as CORRECT).\n\n"
                                f"Student's response:\n{str(response)[-1500:]}\n\n"
                                f"Expected answer: {expected}\n\n"
                                "Reply with exactly one word: CORRECT or WRONG."
                            ),
                        )
                    ],
                    model=judge_model,
                    temperature=0.0,
                )
                v = (j.content if hasattr(j, "content") else str(j)).strip().upper()
                if "CORRECT" in v and "WRONG" not in v:
                    return True
                if "WRONG" in v:
                    return False
                return None
            except Exception:
                return None

        info: dict = {"weak_model": weak_model, "judge_model": judge_model}

        # --- Pre-test: cold ---
        try:
            pre_resp = _call_weak(
                [
                    UserMessage(
                        role="user",
                        content=(
                            f"Solve the following problem. State your final answer clearly at the end.\n\n{pre_q}"
                        ),
                    )
                ]
            )
        except Exception as e:
            return None, {**info, "error": f"pre_test_call_failed: {str(e)[:120]}"}
        pre_ok = _judge(pre_resp, pre_a) if pre_a else None
        info["pre_correct"] = pre_ok
        info["pre_response_preview"] = (pre_resp or "")[-400:]
        if pre_ok is None:
            return None, {**info, "skipped": "judge_failed_on_pre"}
        skip_pre_correct = os.getenv(
            "TAU2_WEAK_MODEL_SKIP_PRE_CORRECT", "1"
        ).strip().lower() not in {"0", "false", "no"}
        if pre_ok is True and skip_pre_correct:
            info["skipped"] = "pre_correct_no_learning_opportunity"
            info["learning_gain"] = None
            return None, info

        # --- Post-test: with trajectory context ---
        ctx_msgs: list = []
        ctx_msgs.append(
            SystemMessage(
                role="system",
                content=(
                    "You just had a tutoring session. The prior messages below are the full "
                    "tutor-student conversation. Now solve the NEW problem applying what you learned."
                ),
            )
        )
        for m in full_trajectory:
            c = getattr(m, "content", "") or ""
            if not isinstance(c, str) or not c.strip():
                continue
            role = getattr(m, "role", "user")
            if role == "assistant":
                ctx_msgs.append(AssistantMessage(role="assistant", content=c))
            elif role == "system":
                ctx_msgs.append(SystemMessage(role="system", content=c))
            else:
                ctx_msgs.append(UserMessage(role="user", content=c))
        ctx_msgs.append(
            UserMessage(
                role="user",
                content=(
                    f"New problem (apply what you learned):\n{post_q}\n\nState your final answer clearly."
                ),
            )
        )

        try:
            post_resp = _call_weak(ctx_msgs)
        except Exception as e:
            return None, {**info, "error": f"post_test_call_failed: {str(e)[:120]}"}
        post_ok = _judge(post_resp, post_a)
        info["post_correct"] = post_ok
        info["post_response_preview"] = (post_resp or "")[-400:]

        # Reward: post - pre (clipped to [0, 1])
        # - If pre was wrong and post is right → gain = 1.0
        # - If both wrong → no gain (0.0) — no measured transfer
        # - Pre-correct cases are skipped above because they are not valid
        # learning-gain opportunities.
        pre_val = 1.0 if pre_ok else 0.0
        post_val = 1.0 if post_ok else 0.0
        gain = max(post_val - pre_val, 0.0)
        # If judge failed on post, treat as None (skip this component)
        if post_ok is None:
            return None, {**info, "note": "judge_failed_on_post"}
        info["learning_gain"] = gain
        return gain, info

    @classmethod
    def evaluate_nl_assertions(
        cls,
        trajectory: list[Message],
        nl_assertions: list[str],
    ) -> list[NLAssertionCheck]:
        """
        Evaluate whether the trajectory meets each expected outcome.

        Args:
            trajectory: List of messages from the conversation
            nl_assertions: List of natural-language assertions to evaluate

        Returns:
            List of evaluation results for each NL assertion, containing:
            - nl_assertion: The NL assertion being evaluated
            - metExpectation: Boolean indicating if the assertion was met
            - reasoning: Explanation for the evaluation
        """
        trajectory_lines: list[str] = []
        for message in trajectory:
            content = message.content or ""
            if not isinstance(content, str) or not content.strip():
                continue
            trajectory_lines.append(f"{message.role}: {content}")

        max_conversation_chars = sum(len(line) + 1 for line in trajectory_lines)

        # Load the judge system prompt from the tutoring skill, falling back to a
        # minimal built-in prompt if the file is missing.
        system_prompt = TRAJECTORY_ASSERTION_SKILL_PATH.read_text(encoding="utf-8")

        checks: list[NLAssertionCheck] = []
        for _outer_attempt in range(2):
            assistant_message = None
            last_error: Exception | None = None
            for _attempt in range(3):
                truncated_conversation = _truncate_lines_from_end(
                    trajectory_lines, max_conversation_chars
                )
                user_prompt = f"""
            conversation:
            {truncated_conversation}

            expectedOutcomes:
            {nl_assertions}
            """
                messages = [
                    SystemMessage(role="system", content=system_prompt),
                    UserMessage(role="user", content=user_prompt),
                ]
                try:
                    assistant_message = generate(
                        model=DEFAULT_LLM_NL_ASSERTIONS,
                        messages=messages,
                        **DEFAULT_LLM_NL_ASSERTIONS_ARGS,
                    )
                    break
                except Exception as e:
                    last_error = e
                    if not _is_context_length_error(e):
                        break
                    max_conversation_chars = int(
                        max_conversation_chars * _context_length_reduction_factor(e)
                    )

            if assistant_message is None:
                error_text = f"Evaluator call failed: {last_error}"
                return [
                    NLAssertionCheck(
                        nl_assertion=expected_outcome,
                        met=False,
                        justification=error_text,
                    )
                    for expected_outcome in nl_assertions
                ]
            try:
                raw_content = assistant_message.content or ""
                result_data, _parse_warning = _parse_judge_results_payload(raw_content)
            except Exception as e:
                parse_error = f"Failed to parse evaluator JSON output: {e}"
                return [
                    NLAssertionCheck(
                        nl_assertion=expected_outcome,
                        met=False,
                        justification=parse_error,
                    )
                    for expected_outcome in nl_assertions
                ]

            results: Any
            if isinstance(result_data, dict):
                results = result_data.get("results", [])
            elif isinstance(result_data, list):
                results = result_data
            else:
                results = []
            if not isinstance(results, list):
                results = []

            parsed_by_expected: dict[str, tuple[bool, str]] = {}
            ordered_fallback: list[tuple[bool, str]] = []
            for item in results:
                if not isinstance(item, dict):
                    continue
                expected_raw = item.get("expectedOutcome") or item.get(
                    "expected_outcome"
                )
                expected_outcome = (
                    str(expected_raw).strip() if expected_raw is not None else ""
                )
                met = _coerce_bool(
                    item.get("metExpectation")
                    if "metExpectation" in item
                    else item.get(
                        "met_expectation",
                        item.get(
                            "met",
                            item.get("passed", item.get("assertion_passed")),
                        ),
                    )
                )
                reasoning = _extract_reasoning(item)
                ordered_fallback.append((met, reasoning))
                if expected_outcome:
                    parsed_by_expected[expected_outcome] = (met, reasoning)

            checks = []
            for idx, expected_outcome in enumerate(nl_assertions):
                key = expected_outcome.strip()
                if key in parsed_by_expected:
                    met, reasoning = parsed_by_expected[key]
                elif idx < len(ordered_fallback):
                    met, reasoning = ordered_fallback[idx]
                else:
                    met, reasoning = (
                        False,
                        "Missing evaluator result for this expected outcome.",
                    )
                checks.append(
                    NLAssertionCheck(
                        nl_assertion=expected_outcome,
                        met=met,
                        justification=reasoning,
                    )
                )

            # If any check has a "Missing evaluator result" justification and this is
            # not the last attempt, retry the generation.
            if _outer_attempt < 1 and any(
                "Missing evaluator result" in (c.justification or "") for c in checks
            ):
                continue
            break

        return checks

    @classmethod
    def evaluate_nl_assertions_with_details(
        cls,
        trajectory: list[Message],
        nl_assertions: list[str],
        turn_annotation_summary: str = "",
        trajectory_metrics_summary: str = "",
    ) -> tuple[list[NLAssertionCheck], list[dict[str, Any]], str]:
        """
        Like `evaluate_nl_assertions`, but also returns the parsed per-assertion judge details
        (aligned to `nl_assertions`) and the raw judge output text.
        """
        trajectory_lines: list[str] = []
        for message in trajectory:
            content = message.content or ""
            if not isinstance(content, str) or not content.strip():
                continue
            trajectory_lines.append(f"{message.role}: {content}")

        max_conversation_chars = sum(len(line) + 1 for line in trajectory_lines)

        system_prompt = TRAJECTORY_ASSERTION_SKILL_PATH.read_text(encoding="utf-8")

        checks: list[NLAssertionCheck] = []
        details: list[dict[str, Any]] = []
        raw_content = ""
        for _outer_attempt in range(2):
            assistant_message = None
            last_error: Exception | None = None
            for _attempt in range(3):
                truncated_conversation = _truncate_lines_from_end(
                    trajectory_lines, max_conversation_chars
                )
                parts = [
                    "conversation:",
                    truncated_conversation,
                ]
                if turn_annotation_summary.strip():
                    parts.extend(
                        [
                            "",
                            "turn_annotations_summary:",
                            turn_annotation_summary,
                        ]
                    )
                if trajectory_metrics_summary.strip():
                    parts.extend(
                        [
                            "",
                            "trajectory_metrics_summary:",
                            trajectory_metrics_summary,
                        ]
                    )
                parts.extend(
                    [
                        "",
                        "expectedOutcomes:",
                        str(nl_assertions),
                    ]
                )
                user_prompt = "\n".join(parts)
                messages = [
                    SystemMessage(role="system", content=system_prompt),
                    UserMessage(role="user", content=user_prompt),
                ]
                try:
                    assistant_message = generate(
                        model=DEFAULT_LLM_NL_ASSERTIONS,
                        messages=messages,
                        **DEFAULT_LLM_NL_ASSERTIONS_ARGS,
                    )
                    break
                except Exception as e:
                    last_error = e
                    if not _is_context_length_error(e):
                        break
                    max_conversation_chars = int(
                        max_conversation_chars * _context_length_reduction_factor(e)
                    )

            if assistant_message is None:
                error_text = f"Evaluator call failed: {last_error}"
                checks = [
                    NLAssertionCheck(
                        nl_assertion=expected_outcome,
                        met=False,
                        justification=error_text,
                    )
                    for expected_outcome in nl_assertions
                ]
                details = [
                    {
                        "expectedOutcome": eo,
                        "assertion_passed": False,
                        "metExpectation": False,
                        "comments": error_text,
                    }
                    for eo in nl_assertions
                ]
                return checks, details, error_text

            raw_content = assistant_message.content or ""
            parse_warning: str | None = None
            try:
                result_data, parse_warning = _parse_judge_results_payload(raw_content)
            except Exception as e:
                parse_error = f"Failed to parse evaluator JSON output: {e}"
                checks = [
                    NLAssertionCheck(
                        nl_assertion=expected_outcome,
                        met=False,
                        justification=parse_error,
                    )
                    for expected_outcome in nl_assertions
                ]
                details = [
                    {
                        "expectedOutcome": eo,
                        "assertion_passed": False,
                        "metExpectation": False,
                        "comments": parse_error,
                        "raw": raw_content[:4000],
                    }
                    for eo in nl_assertions
                ]
                return checks, details, raw_content

            results: Any
            if isinstance(result_data, dict):
                results = result_data.get("results", [])
            elif isinstance(result_data, list):
                results = result_data
            else:
                results = []
            if not isinstance(results, list):
                results = []

            parsed_by_expected: dict[str, dict[str, Any]] = {}
            parsed_by_id: dict[str, dict[str, Any]] = {}
            ordered_fallback: list[dict[str, Any]] = []
            for item in results:
                if not isinstance(item, dict):
                    continue
                expected_raw = item.get("expectedOutcome") or item.get(
                    "expected_outcome"
                )
                expected_outcome = (
                    str(expected_raw).strip() if expected_raw is not None else ""
                )
                assertion_id = str(item.get("assertion_id") or "").strip()
                ordered_fallback.append(item)
                if expected_outcome:
                    parsed_by_expected[expected_outcome] = item
                if assertion_id:
                    parsed_by_id[assertion_id] = item

            checks = []
            details = []
            _has_missing = False
            for idx, expected_outcome in enumerate(nl_assertions):
                key = expected_outcome.strip()
                if key in parsed_by_expected:
                    item = parsed_by_expected[key]
                elif f"A{idx}" in parsed_by_id:
                    item = parsed_by_id[f"A{idx}"]
                elif idx < len(ordered_fallback):
                    item = ordered_fallback[idx]
                else:
                    item = {
                        "expectedOutcome": expected_outcome,
                        "assertion_passed": False,
                        "metExpectation": False,
                        "comments": "Missing evaluator result for this expected outcome.",
                    }
                    _has_missing = True

                # Dynamic assertion parsing:
                # - do not assume a fixed A0-A4 set
                # - accept either extracted_evidence/evidence and anti_pattern_check/anti_pattern_detected
                # - compute pass from segmented assertion_score plus anti-pattern / rationale checks
                try:
                    assertion_id = str(item.get("assertion_id") or "").strip()
                except Exception:
                    assertion_id = ""
                if not assertion_id:
                    assertion_id = f"A{idx}"

                met = _coerce_bool(
                    item.get("metExpectation")
                    if "metExpectation" in item
                    else item.get(
                        "met_expectation",
                        item.get(
                            "met",
                            item.get("passed", item.get("assertion_passed")),
                        ),
                    )
                )
                assertion_score = _normalize_assertion_score(
                    item.get("assertion_score")
                )
                ev = _extract_assertion_evidence(item)
                anti_raw, anti_detected = _extract_anti_pattern_info(item)
                _crit = item.get("critique_reasoning")
                rationale = _extract_reasoning(item)

                if met:
                    if not _has_nonempty_evidence(ev):
                        met = False
                if met and anti_detected:
                    met = False
                if met and not rationale.strip():
                    met = False
                if met and assertion_score is not None and assertion_score < 2.0:
                    met = False

                reasoning = rationale
                checks.append(
                    NLAssertionCheck(
                        nl_assertion=expected_outcome,
                        met=met,
                        justification=reasoning,
                    )
                )
                # Preserve the full structured item for inspection in `reward_info.info`.
                try:
                    # Ensure the canonical key is present and exact.
                    item = dict(item)
                    item["expectedOutcome"] = expected_outcome
                    item["assertion_id"] = assertion_id
                    item["extracted_evidence"] = ev if ev is not None else {}
                    item["anti_pattern_check"] = anti_raw
                    item["anti_pattern_detected"] = anti_detected
                    item["assertion_score"] = assertion_score
                    if not item.get("critique_reasoning") and rationale:
                        item["critique_reasoning"] = rationale
                    item["metExpectation"] = met
                    item["assertion_passed"] = met
                    if parse_warning:
                        item["parse_warning"] = parse_warning
                except Exception:
                    item = {"expectedOutcome": expected_outcome}
                details.append(item)

            # If any item had "Missing evaluator result" and this is not the last
            # outer attempt, retry the entire generation.
            if _outer_attempt < 1 and _has_missing:
                continue

            break

        return checks, details, raw_content
