"""Integrate the pinned TeachArena scoring release without changing upstream scorers."""

from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.data_model.simulation import RewardInfo, SimulationRun, TerminationReason
from tau2.data_model.tasks import RewardType, Task
from tau2.orchestrator.modes import CommunicationMode

EDUCATION_DOMAINS = frozenset({"tutoring", "canvas_tutoring", "edu_agent"})


def evaluate_teacharena(
    simulation: SimulationRun,
    task: Task,
    evaluation_type,
    solo_mode: bool,
    domain: str,
    mode: CommunicationMode,
    env_kwargs: dict | None,
    strict_replay: bool,
    *,
    communicate_scoring: CommunicateScoring,
    customer_language: str | None = None,
) -> RewardInfo:
    """Score educational tasks through an isolated copy of the TeachArena release.

    Educational rubrics are text-only. Live Canvas scoring needs immutable
    post-run snapshots before trajectory replay can safely be implemented.
    Reject both unsupported modes instead of silently producing invalid scores.
    """
    if mode != CommunicationMode.HALF_DUPLEX:
        raise NotImplementedError(
            "TeachArena scoring supports half-duplex text runs only"
        )
    from tau2.domains.edu_agent.utils import CANVAS_MODE

    canvas_mode = (env_kwargs or {}).get("canvas_mode", CANVAS_MODE)
    if domain == "edu_agent" and canvas_mode != "mock":
        raise NotImplementedError(
            "Live Canvas scoring requires an immutable exported snapshot; "
            "replaying write calls against the live Canvas server is disabled. "
            "Use canvas_mode='mock' for scored runs."
        )
    # Keep tau2's premature-termination and absent-criteria behavior.
    if simulation.termination_reason not in {
        TerminationReason.AGENT_STOP,
        TerminationReason.USER_STOP,
    }:
        return RewardInfo(
            reward=0.0,
            reward_basis=None,
            info={
                "note": f"Simulation terminated prematurely: {simulation.termination_reason.value}"
            },
        )
    if task.evaluation_criteria is None:
        return RewardInfo(
            reward=1.0, reward_basis=None, info={"note": "No evaluation criteria"}
        )
    from tau2.evaluator.teacharena.evaluator import EvaluationType, evaluate_simulation

    requested = getattr(evaluation_type, "value", evaluation_type)
    basis = set(task.evaluation_criteria.reward_basis)
    if RewardType.STUDENT_OUTCOME in basis:
        state_messages = [
            message
            for message in simulation.messages
            if message.role == "user"
            and all(
                isinstance((message.raw_data or {}).get(key), dict)
                for key in (
                    "student_state_before",
                    "student_state_after",
                    "student_state_update",
                )
            )
        ]
        needs_post_quiz = bool(
            getattr(task.user_scenario.instructions, "post_quiz", None)
        )
        if not state_messages or (
            needs_post_quiz
            and not any(
                (message.raw_data or {}).get("is_post_quiz")
                for message in state_messages
            )
        ):
            raise NotImplementedError(
                "STUDENT_OUTCOME scoring requires student state updates and, when "
                "declared, a post-quiz response. The current Qwen-Max dialogue "
                "simulator does not implement that protocol; a partial score "
                "must not be reported as the complete benchmark reward."
            )
    if requested == "all":
        if task.task_type == "situated_tutoring" or basis & {
            RewardType.TUTORING_NL_ASSERTIONS,
            RewardType.TURN_DENSE,
            RewardType.TRAJECTORY_METRICS,
            RewardType.STUDENT_OUTCOME,
            RewardType.WEAK_MODEL_OUTCOME,
        }:
            selected = EvaluationType.SITUATED_TUTORING
        elif RewardType.CONTENT_QUALITY in basis:
            selected = EvaluationType.ALL_WITH_CONTENT_QUALITY
        elif RewardType.NL_ASSERTION in basis:
            selected = EvaluationType.ALL_WITH_NL_ASSERTIONS
        else:
            selected = EvaluationType.ALL
    else:
        try:
            selected = EvaluationType(requested)
        except ValueError as exc:
            raise NotImplementedError(
                f"TeachArena does not define scoring mode {requested!r}"
            ) from exc
    reward = evaluate_simulation(
        simulation=simulation,
        task=task,
        evaluation_type=selected,
        solo_mode=solo_mode,
        domain=domain,
        env_kwargs=env_kwargs,
        strict_replay=strict_replay,
        communicate_scoring=communicate_scoring,
        customer_language=customer_language,
    )
    reward.info = reward.info or {}
    reward.info["evaluator"] = {
        "name": "TeachArena",
        "revision": "d9a673dc7c32d45df6c08a05e70d276da9e8a164",
        "evaluation_type": selected.value,
    }
    return reward
