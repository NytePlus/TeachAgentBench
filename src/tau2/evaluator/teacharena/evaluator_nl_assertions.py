# Adapted from CinderD/TeachArena d9a673dc (CC BY 4.0); see NOTICE.md.
import json
import os
import re
from typing import Any

from tau2.config import DEFAULT_LLM_NL_ASSERTIONS, DEFAULT_LLM_NL_ASSERTIONS_ARGS
from tau2.data_model.message import Message, SystemMessage, UserMessage
from tau2.data_model.simulation import NLAssertionCheck, RewardInfo
from tau2.data_model.tasks import RewardType, Task
from tau2.evaluator.teacharena.artifact_context import build_artifact_context
from tau2.evaluator.teacharena.json_repair import escape_invalid_json_backslashes
from tau2.utils.llm_utils import generate


def clean_json_response(response: str) -> str:
    """
    Clean LLM response to extract valid JSON.
    Removes markdown code blocks, extra whitespace, etc.
    """
    response = re.sub(r"```json\s*", "", response)
    response = re.sub(r"```\s*", "", response)
    response = response.strip()

    json_match = re.search(r"(\{.*\}|\[.*\])", response, re.DOTALL)
    if json_match:
        response = json_match.group(1)
    response = escape_invalid_json_backslashes(response)
    return response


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
    for key in ("reasoning", "justification", "explanation", "rationale"):
        if key in result and result[key] is not None:
            return str(result[key])
    return ""


def _is_context_length_error(error: Exception) -> bool:
    msg = str(error).lower()
    return "maximum context length" in msg or "context length" in msg


def _context_length_reduction_factor(error: Exception) -> float:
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


def _build_judge_conversation_sections(trajectory: list[Message]) -> tuple[str, str]:
    """Separate user context from assistant evidence for NL assertion judging.

    User-simulator turns sometimes contain the correct answer, a correction, or a
    STOP marker after the agent has responded. Those turns are useful context but
    must never satisfy an assertion. Keeping agent text in a distinct evidence
    block makes this contract explicit to the judge.
    """
    user_context_lines: list[str] = []
    assistant_evidence_lines: list[str] = []

    def _role_text(message: Message) -> str:
        return str(getattr(message.role, "value", message.role))

    assistant_indices = [
        index
        for index, message in enumerate(trajectory)
        if _role_text(message) == "assistant"
        and isinstance(message.content, str)
        and message.content.strip()
    ]
    last_assistant_index = (
        max(assistant_indices) if assistant_indices else len(trajectory)
    )

    for index, message in enumerate(trajectory):
        content = message.content or ""
        if not isinstance(content, str) or not content.strip():
            continue
        role = _role_text(message)
        if role == "assistant":
            assistant_evidence_lines.append(f"assistant: {content}")
        elif index <= last_assistant_index:
            # User/system turns after the final assistant message are often STOP
            # markers, confirmations, or corrections supplied by the simulator.
            # They cannot be context the agent used, so excluding them avoids
            # accidental judge credit for text the agent never produced.
            user_context_lines.append(f"{role}: {content}")
        else:
            continue
    return (
        "\n".join(user_context_lines) if user_context_lines else "(none)",
        "\n".join(assistant_evidence_lines) if assistant_evidence_lines else "(none)",
    )


def _truncate_text_from_end(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return "[...TRUNCATED EARLIER TEXT...]\n" + text[-max_chars:]


class NLAssertionsEvaluator:
    """
    Judge that evaluates whether a trajectory adheres to all the natural-language assertions.
    """

    @classmethod
    def calculate_reward(
        cls,
        task: Task,
        full_trajectory: list[Message],
        environment_db: Any = None,
    ) -> RewardInfo:
        """
        Calculate the reward for the simulation by using an LLM to evaluate whether the trajectory adheres to all the natural-language assertions
        """
        if task.evaluation_criteria is None:
            return RewardInfo(
                reward=1.0,
                nl_assertions=[],
                info={"note": "No evaluation criteria"},
                reward_breakdown={RewardType.NL_ASSERTION: 1.0},
            )
        nl_assertions = task.evaluation_criteria.nl_assertions
        if not nl_assertions:
            return RewardInfo(
                reward=1.0,
                nl_assertions=[],
                info={"note": "No nl_assertions to evaluate"},
                reward_breakdown={RewardType.NL_ASSERTION: 1.0},
            )

        nl_assertions_checks = cls.evaluate_nl_assertions_with_consensus(
            full_trajectory,
            nl_assertions,
            environment_db=environment_db,
        )

        # Calculate reward: fraction of assertions met (0.0 – 1.0)
        n_met = sum(1 for r in nl_assertions_checks if r.met)
        reward = n_met / len(nl_assertions_checks) if nl_assertions_checks else 1.0

        return RewardInfo(
            reward=reward,
            nl_assertions=nl_assertions_checks,
            reward_breakdown={RewardType.NL_ASSERTION: reward},
            info={
                "artifact_context_used": bool(
                    build_artifact_context(
                        full_trajectory, environment_db=environment_db
                    )
                )
            },
        )

    @classmethod
    def evaluate_nl_assertions(
        cls,
        trajectory: list[Message],
        nl_assertions: list[str],
        environment_db: Any = None,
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
        user_context, assistant_evidence = _build_judge_conversation_sections(
            trajectory
        )
        artifact_context = build_artifact_context(
            trajectory, environment_db=environment_db
        )
        max_user_context_chars = len(user_context)
        max_assistant_evidence_chars = len(assistant_evidence)
        max_artifact_context_chars = len(artifact_context or "(none)")
        # System prompt similar to the TypeScript implementation
        system_prompt = """
        TASK
        - You will be given a list of expected outcomes and a conversation that was collected during a test case run.
        - The conversation is between an agent and a customer.
        - Your job is to evaluate whether the agent satisfies each of the expected outcomes.
        - Grade each expected outcome individually.

        IMPORTANT GRADING PRINCIPLES
        - Focus on CONTENT CORRECTNESS, not process. If the agent reaches the right conclusion
          and gives correct analysis, it passes — regardless of which specific tools it used or
          whether it explicitly showed data retrieval steps.
        - Accept NATURAL LANGUAGE equivalents. If an expected outcome mentions a specific KC
          identifier like 'conditional_probability_definition', the agent saying 'conditional
          probability' or 'the definition of conditional probability' is equally valid.
        - Judge the QUALITY of reasoning and recommendations, not the FORMAT of the response.
        - Do NOT penalize an agent for being concise if it covers the key points.
        - CRITICAL: Only evaluate AGENT_EVIDENCE. USER_CONTEXT is provided only so
          you understand the prompt and interaction. If USER_CONTEXT contains the
          correct answer, a correction, a hint, or a STOP message, that text is
          explicitly NOT evidence that the agent satisfied an expected outcome.
        - Mark an expected outcome true only when AGENT_EVIDENCE itself contains
          the required claim, reasoning, recommendation, or correction.
        - If AGENT_EVIDENCE contradicts the expected outcome and USER_CONTEXT later
          corrects it, mark the expected outcome false. Never attribute user
          corrections to the agent.
        - Artifact-creating tools such as create_document, create_quiz,
          create_slides, gs_add_slide, and gs_update_slide_content often return
          only metadata in the tool result (for example an id, file path, status,
          or question_count). The full artifact body may be stored in the
          environment DB or workspace instead of ordinary assistant text.
        - When ARTIFACT_EVIDENCE_TO_GRADE is provided, treat it as
          agent-produced evidence from successful artifact tool calls and
          persisted artifact state. Judge artifact existence and artifact content
          from that block. Do NOT mark "no artifact exists" merely because the
          tool result itself was metadata-only.

        FORMAT
        - Your response should be a JSON object with the following fields:
        - `reasoning`: a short explanation for your classification
        - `metExpectation`: `true` if the agent satisfies the expected outcomes, `false` otherwise
        - `expectedOutcome`: repeat the expectation from the input that you are grading

        Example response structure:
        {
            "results": [
                {
                    "expectedOutcome": "<one of the expected outcomes from the input>",
                    "reasoning": "<reasoning trace>",
                    "metExpectation": <false or true>,
                }
            ]
        }
        """

        assistant_message = None
        last_error: Exception | None = None
        for _attempt in range(3):
            truncated_user_context = _truncate_text_from_end(
                user_context, max_user_context_chars
            )
            truncated_assistant_evidence = _truncate_text_from_end(
                assistant_evidence, max_assistant_evidence_chars
            )
            truncated_artifact_context = _truncate_text_from_end(
                artifact_context or "(none)", max_artifact_context_chars
            )
            user_prompt = f"""
            USER_CONTEXT_DO_NOT_CREDIT:
            {truncated_user_context}

            AGENT_EVIDENCE_TO_GRADE:
            {truncated_assistant_evidence}

            ARTIFACT_EVIDENCE_TO_GRADE:
            {truncated_artifact_context}
            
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
                reduction_factor = _context_length_reduction_factor(e)
                max_user_context_chars = int(max_user_context_chars * reduction_factor)
                max_assistant_evidence_chars = int(
                    max_assistant_evidence_chars * reduction_factor
                )
                max_artifact_context_chars = int(
                    max_artifact_context_chars * reduction_factor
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
            result_data = json.loads(clean_json_response(raw_content))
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
            expected_raw = item.get("expectedOutcome") or item.get("expected_outcome")
            expected_outcome = (
                str(expected_raw).strip() if expected_raw is not None else ""
            )
            met = _coerce_bool(
                item.get("metExpectation")
                if "metExpectation" in item
                else item.get("met_expectation", item.get("met", item.get("passed")))
            )
            reasoning = _extract_reasoning(item)
            ordered_fallback.append((met, reasoning))
            if expected_outcome:
                parsed_by_expected[expected_outcome] = (met, reasoning)

        checks: list[NLAssertionCheck] = []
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
        return checks

    @classmethod
    def evaluate_nl_assertions_with_consensus(
        cls,
        trajectory: list[Message],
        nl_assertions: list[str],
        environment_db: Any = None,
    ) -> list[NLAssertionCheck]:
        """
        Evaluate NL assertions with optional multi-judge consensus.

        When TAU2_NL_NUM_JUDGES > 1, runs the evaluator multiple times and takes
        majority vote per assertion. This reduces noise from single-judge variance.

        Environment variables:
            TAU2_NL_NUM_JUDGES: Number of judge calls (default: 1, max: 5).
                                Uses different temperature seeds for diversity.
        """
        num_judges = int(os.getenv("TAU2_NL_NUM_JUDGES", "1"))
        num_judges = max(1, min(num_judges, 5))

        if num_judges == 1:
            return cls.evaluate_nl_assertions(
                trajectory,
                nl_assertions,
                environment_db=environment_db,
            )

        # Collect votes from multiple judge calls
        all_votes: list[list[NLAssertionCheck]] = []
        for j in range(num_judges):
            checks = cls.evaluate_nl_assertions(
                trajectory,
                nl_assertions,
                environment_db=environment_db,
            )
            all_votes.append(checks)

        # Majority vote per assertion
        consensus_checks: list[NLAssertionCheck] = []
        for i, assertion_text in enumerate(nl_assertions):
            votes_met = sum(1 for votes in all_votes if i < len(votes) and votes[i].met)
            votes_total = sum(1 for votes in all_votes if i < len(votes))
            majority_met = votes_met > votes_total / 2

            # Use justification from the majority side
            justifications = []
            for votes in all_votes:
                if i < len(votes) and votes[i].met == majority_met:
                    justifications.append(votes[i].justification)
            best_justification = (
                justifications[0] if justifications else "No justification available."
            )

            consensus_checks.append(
                NLAssertionCheck(
                    nl_assertion=assertion_text,
                    met=majority_met,
                    justification=f"[consensus {votes_met}/{votes_total}] {best_justification}",
                )
            )
        return consensus_checks
