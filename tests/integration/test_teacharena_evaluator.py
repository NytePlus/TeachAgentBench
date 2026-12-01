"""Offline contracts for educational scoring alongside the upstream evaluator."""

from types import SimpleNamespace

import pytest

from tau2.data_model.message import AssistantMessage
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.data_model.tasks import EvaluationCriteria, RewardType, Task, UserScenario
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.modes import CommunicationMode


def _task(**criteria):
    return Task(
        id="teaching-check",
        user_scenario=UserScenario(instructions="Explain the evidence to the teacher."),
        evaluation_criteria=EvaluationCriteria(**criteria),
    )


def _simulation(
    content="The class needs worked examples.", termination=TerminationReason.AGENT_STOP
):
    return SimulationRun(
        id="offline-run",
        task_id="teaching-check",
        start_time="2026-12-01T00:00:00Z",
        end_time="2026-12-01T00:00:01Z",
        duration=1,
        termination_reason=termination,
        messages=[AssistantMessage(role="assistant", content=content)],
    )


def _score(task, simulation=None, **kwargs):
    return evaluate_simulation(
        simulation=simulation or _simulation(),
        task=task,
        evaluation_type=kwargs.pop("evaluation_type", EvaluationType.ALL),
        solo_mode=False,
        domain=kwargs.pop("domain", "edu_agent"),
        communicate_scoring=CommunicateScoring(scorer="substring"),
        env_kwargs=kwargs.pop("env_kwargs", {"canvas_mode": "mock"}),
        **kwargs,
    )


def test_teaching_metadata_survives_round_trip():
    raw = {
        "id": "student-profile",
        "task_type": "situated_tutoring",
        "discipline": "Mathematics",
        "user_scenario": {
            "instructions": {
                "domain": "tutoring",
                "reason_for_call": "Understand fractions",
                "task_instructions": "Ask for help",
                "student_model": {"knowledge_profile": {"fractions": 0.2}},
                "post_quiz": {"question": "What is one half of one half?"},
            }
        },
        "evaluation_criteria": {
            "reward_basis": [
                "PROCESS",
                "GOAL_STATE",
                "RESPONSE_CHECK",
                "CONTENT_QUALITY",
            ],
            "process_constraints": [{"type": "read_before_write"}],
            "expected_goal_state": {"messages": [{"to": "student"}]},
            "response_checks": [{"type": "contains", "value": "fractions"}],
            "artifact_type": "document",
            "gold_trajectory": [{"name": "read_student"}],
            "task_specific_assertion_weight": 0.25,
        },
    }
    restored = Task.model_validate_json(Task.model_validate(raw).model_dump_json())
    assert restored.task_type == raw["task_type"]
    assert restored.discipline == raw["discipline"]
    assert (
        restored.user_scenario.instructions.student_model
        == raw["user_scenario"]["instructions"]["student_model"]
    )
    assert (
        restored.user_scenario.instructions.post_quiz
        == raw["user_scenario"]["instructions"]["post_quiz"]
    )
    for key, value in raw["evaluation_criteria"].items():
        assert restored.evaluation_criteria.model_dump(mode="json")[key] == value


@pytest.mark.parametrize(
    "content,expected", [("Use worked examples.", 1.0), ("Just read again.", 0.0)]
)
def test_response_check_gates_education_reward(content, expected):
    result = _score(
        _task(
            reward_basis=[RewardType.RESPONSE_CHECK],
            response_checks=[{"type": "contains", "value": "worked examples"}],
        ),
        _simulation(content),
    )
    assert result.reward == expected
    assert result.reward_breakdown[RewardType.RESPONSE_CHECK] == expected
    assert result.info["evaluator"]["name"] == "TeachArena"


@pytest.mark.parametrize(
    "termination",
    [
        TerminationReason.MAX_STEPS,
        TerminationReason.TOO_MANY_ERRORS,
        TerminationReason.PROVIDER_EMPTY_RESPONSE,
    ],
)
def test_incomplete_runs_do_not_receive_a_passing_score(termination):
    result = _score(_task(reward_basis=[]), _simulation(termination=termination))
    assert result.reward == 0


def test_no_criteria_is_neutral():
    task = _task()
    task.evaluation_criteria = None
    assert _score(task).reward == 1


def test_live_canvas_scoring_rejects_before_constructing_environment(monkeypatch):
    from tau2.registry import registry

    def forbidden(*args, **kwargs):
        raise AssertionError("Scoring must not replay live Canvas writes")

    monkeypatch.setattr(registry, "get_env_constructor", forbidden)
    with pytest.raises(NotImplementedError, match="immutable exported snapshot"):
        _score(_task(), env_kwargs={"canvas_mode": "docker"})


def test_full_duplex_requires_a_separate_educational_rubric():
    with pytest.raises(NotImplementedError, match="half-duplex"):
        _score(_task(), mode=CommunicationMode.FULL_DUPLEX)


def test_loading_teacharena_does_not_patch_upstream_nl_judge():
    from tau2.evaluator import evaluator_nl_assertions as upstream

    before = upstream.NLAssertionsEvaluator
    before_builder = getattr(upstream, "_build_judge_conversation_sections", None)
    _score(_task(reward_basis=[]))
    assert upstream.NLAssertionsEvaluator is before
    assert (
        getattr(upstream, "_build_judge_conversation_sections", None) is before_builder
    )
    assert _score(_task(reward_basis=[]), domain="mock", env_kwargs={}).reward == 1


@pytest.mark.parametrize("delivered,expected", [(True, 1), (False, 0)])
def test_goal_state_gates_reward_and_replay_arguments_are_forwarded(
    monkeypatch, delivered, expected
):
    from tau2.registry import registry

    constructor_calls = []
    replay_calls = []

    class SnapshotEnvironment:
        def __init__(self, **kwargs):
            constructor_calls.append(kwargs)
            messages = (
                {
                    "message": SimpleNamespace(
                        student_id="student",
                        body="Practice fractions",
                        subject="Next step",
                    )
                }
                if delivered
                else {}
            )
            self.tools = SimpleNamespace(db=SimpleNamespace(messages=messages))

        def set_state(self, **kwargs):
            replay_calls.append(kwargs)

        def get_db_hash(self):
            return "snapshot"

        def get_user_db_hash(self):
            return None

    monkeypatch.setattr(
        registry, "get_env_constructor", lambda domain: SnapshotEnvironment
    )
    result = _score(
        _task(
            reward_basis=[RewardType.GOAL_STATE],
            expected_goal_state={
                "messages": [{"to": "student", "contains": ["fractions"]}]
            },
        ),
        env_kwargs={"canvas_mode": "mock", "dataset_revision": "fixture"},
        strict_replay=False,
    )
    assert result.reward == expected
    assert result.reward_breakdown[RewardType.GOAL_STATE] == expected
    assert len(constructor_calls) == 2
    assert all(call["dataset_revision"] == "fixture" for call in constructor_calls)
    assert all(call["strict"] is False for call in replay_calls)


def test_tutoring_feature_helpers_are_bound():
    from tau2.evaluator.teacharena.evaluator_tutoring_trajectory import (
        _compute_trajectory_skill_metrics,
    )

    # The release used star imports, which omit its private helper functions.
    assert _compute_trajectory_skill_metrics([], full_trajectory=[]) == ({}, [])


@pytest.mark.parametrize(
    "domain,taskset",
    [
        ("tutoring", "stage0_situated_tutoring"),
        ("edu_agent", "stage1_pedagogical_judgment"),
        ("edu_agent", "stage2_teaching_workflows"),
        ("canvas_tutoring", "canvas_tutoring"),
    ],
)
def test_education_runs_bind_dataset_personas_without_customer_overrides(
    domain, taskset
):
    from tau2.data_model.language import TaskSelection
    from tau2.multilingual.runtime import load_language, resolve_task

    loaded = load_language(
        "en",
        domain,
        mode="text",
        pack_extension="teachagent",
        selection=TaskSelection(task_set_name=taskset),
    )
    context = resolve_task(loaded, loaded.tasks[0], seed=1)
    assert context.persona is None
    assert context.domain_revision.startswith("teachagent-text-v1:")
    assert context.task_sha256


@pytest.mark.parametrize("language,mode", [("zh", "text"), ("en", "voice")])
def test_unpublished_education_modes_fail_before_provider_setup(language, mode):
    from tau2.data_model.simulation import TextRunConfig, VoiceRunConfig

    config_type = TextRunConfig if mode == "text" else VoiceRunConfig
    with pytest.raises(ValueError, match="English text tasks only"):
        kwargs = {"audio_native_config": {}} if mode == "voice" else {}
        config_type(language=language, domain="tutoring", **kwargs)


def test_optional_metadata_does_not_change_upstream_task_fingerprints():
    from tau2.multilingual.runtime import task_payload

    task = _task(reward_basis=[])
    payload = task_payload(task)
    assert "task_type" not in payload
    assert "discipline" not in payload
    assert "process_constraints" not in payload["evaluation_criteria"]
    assert "response_checks" not in payload["evaluation_criteria"]
    task.task_type = "educational_intelligence"
    task.evaluation_criteria.response_checks = [
        {"type": "contains", "value": "evidence"}
    ]
    updated = task_payload(task)
    assert updated["task_type"] == "educational_intelligence"
    assert (
        updated["evaluation_criteria"]["response_checks"]
        == task.evaluation_criteria.response_checks
    )


@pytest.mark.parametrize(
    "domain,stage,user",
    [
        ("tutoring", "stage0_situated_tutoring", "teachagent_student"),
        ("edu_agent", "stage2_teaching_workflows", "user_simulator"),
    ],
)
def test_text_run_completes_and_saves_results_without_provider_calls(
    monkeypatch, tmp_path, domain, stage, user
):
    """Exercise the real runner with deterministic model replies and no judges."""
    from tau2.agent import llm_agent
    from tau2.data_model.simulation import TextRunConfig
    from tau2.domains.edu_agent.dataset import load_tasks
    from tau2.registry import registry
    from tau2.runner.batch import run_domain
    from tau2.user import user_simulator

    task = load_tasks(stage)[0].model_copy(deep=True)
    # This integration case checks protocol/provenance/checkpoint wiring; scoring
    # contracts are checked separately above without paid rubric model calls.
    task.evaluation_criteria = None
    task.initial_state = None
    taskset = "education_offline_protocol"
    monkeypatch.setitem(registry._tasks, taskset, lambda task_split_name=None: [task])
    user_replies = iter(["Can you help me understand?", "I understand now. ###STOP###"])
    monkeypatch.setattr(
        llm_agent,
        "generate",
        lambda **kwargs: AssistantMessage(
            role="assistant", content="Let's reason through one worked example."
        ),
    )
    monkeypatch.setattr(
        user_simulator,
        "generate",
        lambda **kwargs: AssistantMessage(role="assistant", content=next(user_replies)),
    )
    config = TextRunConfig(
        domain=domain,
        task_set_name=taskset,
        user=user,
        llm_agent="offline-agent",
        llm_user="offline-user",
        num_tasks=1,
        num_trials=1,
        max_concurrency=1,
        max_steps=8,
        max_retries=0,
        save_to=str(tmp_path / "run"),
    )
    results = run_domain(config)
    assert len(results.simulations) == 1
    simulation = results.simulations[0]
    assert simulation.termination_reason == TerminationReason.USER_STOP
    assert simulation.reward_info.reward == 1
    assert simulation.language_context.persona is None
    assert (tmp_path / "run" / "results.json").is_file()


def test_missing_student_outcome_protocol_cannot_silently_drop_reward_component():
    task = _task(reward_basis=[RewardType.STUDENT_OUTCOME])
    with pytest.raises(NotImplementedError, match="student state updates"):
        _score(task)
