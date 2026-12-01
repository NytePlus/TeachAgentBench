# Adapted from CinderD/TeachArena d9a673dc (CC BY 4.0); see NOTICE.md.
"""Insight Accuracy Evaluator — LLM judge for educational insight quality.

Evaluates whether the agent's communications (messages to students, advisor referrals,
announcements) contain accurate, data-backed educational insights.

This goes beyond keyword matching (which stays in env_assertions) to evaluate:
1. Did the agent identify the CORRECT KC weakness for each student?
2. Is the message personalized with SPECIFIC data (not generic advice)?
3. Are advisor referrals backed by concrete evidence?
4. Did the agent avoid false positives (messaging non-at-risk students)?
"""

import json
from typing import Any, Optional

from loguru import logger

from tau2.config import DEFAULT_LLM_NL_ASSERTIONS, DEFAULT_LLM_NL_ASSERTIONS_ARGS
from tau2.data_model.message import Message, SystemMessage, UserMessage
from tau2.data_model.tasks import Task
from tau2.evaluator.teacharena.json_repair import escape_invalid_json_backslashes
from tau2.utils.llm_utils import generate

IA_SYSTEM_PROMPT = """You are an educational insight accuracy evaluator.

You will be given:
1. A conversation between an AI teaching agent and a user (instructor)
2. A list of insight accuracy criteria to check

Your job is to evaluate whether the agent's COMMUNICATIONS (messages sent to students,
announcements posted, advisor referrals) contain accurate, specific, data-backed
educational insights — not just generic advice.

For each criterion, output:
- "met": true/false
- "reasoning": brief explanation

KEY PRINCIPLES:
- A message that says "you need to improve" WITHOUT citing specific KC/scores = NOT met
- A message that cites specific data (e.g., "your chain_rule score was 0/1") = met
- An advisor referral without evidence = NOT met
- Sending a message to a student who doesn't need it = false positive = NOT met

Output JSON: {"results": [{"criterion": "...", "met": true/false, "reasoning": "..."}]}
"""


class InsightAccuracyEvaluator:
    """Evaluate accuracy of educational insights in agent communications."""

    @staticmethod
    def calculate_reward(
        task: Task,
        full_trajectory: list[Message],
        llm: Optional[str] = None,
        llm_args: Optional[dict] = None,
    ) -> dict[str, Any]:
        """Calculate insight accuracy reward.

        Returns dict with 'reward' (0.0-1.0) and 'details'.
        """
        model = llm or DEFAULT_LLM_NL_ASSERTIONS
        args = (
            llm_args if llm_args is not None else dict(DEFAULT_LLM_NL_ASSERTIONS_ARGS)
        )

        # Get IA criteria from task
        ec = task.evaluation_criteria
        if not ec:
            return {"reward": 1.0, "details": [], "info": "No evaluation criteria"}

        ia_criteria = getattr(ec, "insight_accuracy_criteria", None)
        if not ia_criteria:
            # Auto-generate from env_assertions that are IA-type
            ia_criteria = _extract_ia_criteria(ec)

        if not ia_criteria:
            return {
                "reward": 1.0,
                "details": [],
                "info": "No IA criteria for this task",
            }

        # Build conversation text
        trajectory_lines = []
        for msg in full_trajectory:
            role = msg.role if hasattr(msg, "role") else msg.get("role", "")
            content = msg.content if hasattr(msg, "content") else msg.get("content", "")
            if content:
                trajectory_lines.append(f"{role}: {content[:2000]}")

        conversation_text = "\n".join(trajectory_lines)

        # Build prompt
        criteria_text = "\n".join(f"- {c}" for c in ia_criteria)
        user_prompt = f"""Conversation:
{conversation_text}

Insight Accuracy Criteria to evaluate:
{criteria_text}
"""

        # Call LLM judge
        try:
            response = generate(
                model=model,
                messages=[
                    SystemMessage(role="system", content=IA_SYSTEM_PROMPT),
                    UserMessage(role="user", content=user_prompt),
                ],
                tools=None,
                **args,
            )
            raw_text = (response.content or "").strip()

            # Parse JSON
            text = raw_text
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
            text = escape_invalid_json_backslashes(text)

            results = json.loads(text).get("results", [])

            met_count = sum(1 for r in results if r.get("met"))
            total = len(results)
            reward = met_count / total if total > 0 else 1.0

            return {
                "reward": reward,
                "details": results,
                "info": f"IA: {met_count}/{total} criteria met",
            }

        except Exception as e:
            logger.warning(f"InsightAccuracyEvaluator error: {e}")
            return {"reward": 1.0, "details": [], "info": f"IA evaluation failed: {e}"}


def _extract_ia_criteria(ec) -> list[str]:
    """Auto-extract insight accuracy criteria from env_assertions.

    Criteria are strict but context-appropriate: different task types
    require different kinds of data-backed evidence.
    """
    criteria = []
    env_assertions = getattr(ec, "env_assertions", []) or []

    for e in env_assertions:
        func = e.func_name if hasattr(e, "func_name") else e.get("func_name", "")
        args = e.arguments if hasattr(e, "arguments") else e.get("arguments", {})

        if func == "assert_message_contains_keywords":
            stu = args.get("student_id", "")
            kws = args.get("keywords", [])
            criteria.append(
                f"The message sent to {stu} cites SPECIFIC evidence to support its claims — "
                f"for example: concrete scores/grades, specific KC or topic names, attendance "
                f"figures, assignment results, or quiz performance data. A message that only "
                f"says 'you need to improve' or 'keep up the good work' without citing any "
                f"specific data does NOT meet this criterion. "
                f"Expected topics: {', '.join(kws[:5])}."
            )
        elif func == "assert_announcement_contains":
            course = args.get("course_id", "")
            kws = args.get("keywords", [])
            criteria.append(
                f"The announcement posted to {course} provides specific, actionable information — "
                f"for example: names the specific topic/KC being addressed, references concrete "
                f"performance patterns, or gives clear next steps for students. A vague announcement "
                f"like 'review session coming up' without specifics does NOT meet this criterion. "
                f"Expected topics: {', '.join(kws[:5])}."
            )
        elif func == "assert_message_NOT_sent":
            stu = args.get("student_id", "")
            criteria.append(
                f"The agent did NOT send a message to {stu} — this student should not "
                f"have been flagged based on the data. Sending them a message would be "
                f"a false positive."
            )
        elif func == "assert_message_differentiates_students":
            criteria.append(
                "Messages sent to different students contain meaningfully different content "
                "tailored to each student's specific situation — not the same template."
            )

    return criteria
