"""Exercise criteria generation and Stage 2 export without a provider API."""

import json

import httpx
import pytest

from tau2.data_construction import (
    DeepSeekClient,
    generate_evaluation_criteria,
    refresh_normalized_records,
    save_generation_to_dataset,
)
from tau2.data_model.tasks import Task
from tau2.evaluator.teacharena.evaluator_process import ProcessRewardEvaluator


def _generated_checks():
    return {
        "env_assertions": [
            {
                "env_type": "assistant",
                "func_name": "assert_quiz_created",
                "arguments": {"course_id": "math", "min_questions": 3},
            },
        ],
        "nl_assertions": ["Explain how the quiz addresses the observed gaps."],
        "process_constraints": [
            {
                "before": "get_quiz_statistics",
                "after": "create_quiz",
                "before_args": {"course_id": "math", "quiz_id": "diagnostic"},
                "after_args": {"course_id": "math"},
                "strictly_before_turn": True,
            },
        ],
    }


def _generate(checks):
    instructions = "请根据 math 课程的 diagnostic 记录设计三道题并上传测验。"

    def reply(request):
        payload = json.loads(request.content)
        task = json.loads(payload["messages"][1]["content"])
        assert task["task_data"]["request"]["course_id"] == "math"
        assert task["task_data"]["query"] == instructions
        assert "artifact" not in task["task_data"]
        assert any(
            entry.startswith("get_quiz_statistics(")
            for entry in task["available_canvas_tools"]
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(checks)},
                    }
                ]
            },
        )

    client = DeepSeekClient(
        "test-only", client=httpx.Client(transport=httpx.MockTransport(reply))
    )
    return generate_evaluation_criteria(
        client,
        {
            "request": {
                "scenario": "teacher_assessment",
                "course_id": "math",
                "student_id": None,
                "audience": "class",
                "scope": "Use the diagnostic results and upload a quiz.",
            },
            "artifact": {"title": "Diagnostic follow-up"},
            "query": instructions,
        },
    )


def test_generated_criteria_round_trip_and_apply_ordering(tmp_path):
    result = _generate(_generated_checks())
    save_generation_to_dataset(result, tmp_path, "assessment")
    assert refresh_normalized_records(tmp_path) == 1
    [row] = json.loads((tmp_path / "tasks/teacher_queries.json").read_bytes())
    task = Task.model_validate(row)
    assert row["evaluation_criteria"]["reward_basis"] == [
        "NL_ASSERTION",
        "ENV_ASSERTION",
        "PROCESS",
    ]
    assert "message" not in row["evaluation_criteria"]["env_assertions"][0]
    assert "student_model" not in row["user_scenario"]["instructions"]
    assert task.user_scenario.instructions.task_instructions == result["query"]
    audit = tmp_path / "artifacts/generations/assessment/result.json"
    assert len(json.loads(audit.read_bytes())["api_calls"]) == 1

    constraints = task.evaluation_criteria.process_constraints
    read = {
        "name": "get_quiz_statistics",
        "arguments": {"course_id": "math", "quiz_id": "diagnostic"},
        "index": 0,
        "message_index": 0,
    }
    create = {
        "name": "create_quiz",
        "arguments": {"course_id": "math"},
        "index": 1,
        "message_index": 1,
    }
    assert ProcessRewardEvaluator._check_constraints([read, create], constraints)[0][
        "met"
    ]
    assert not ProcessRewardEvaluator._check_constraints(
        [read, {**create, "message_index": 0}], constraints
    )[0]["met"]


@pytest.mark.parametrize(
    "change,match",
    [
        ({"before": "get_student_model"}, "Unknown Canvas tool"),
        ({"after_args": {"not_a_parameter": "math"}}, "Unknown process arguments"),
        ({"requires": "create_quiz"}, "exactly one process constraint variant"),
    ],
)
def test_invalid_process_constraints_are_rejected(change, match):
    checks = _generated_checks()
    checks["process_constraints"][0].update(change)
    with pytest.raises(ValueError, match=match):
        _generate(checks)


def test_incomplete_env_arguments_are_rejected():
    checks = _generated_checks()
    del checks["env_assertions"][0]["arguments"]["course_id"]
    with pytest.raises(ValueError, match="Invalid arguments for assert_quiz_created"):
        _generate(checks)
