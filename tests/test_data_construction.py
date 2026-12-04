"""Contract and answer-isolation tests; no live API credentials needed."""

import json

import httpx
import pytest
from pydantic import ValidationError

from tau2.data_construction import (
    SolveRequest,
    StudentAnswerGenerator,
    load_ability_catalog,
)
from tau2.data_construction.generator import DeepSeekClient
from tau2.data_construction.models import StudentAnswer
from tau2.data_construction.questions import CanvasQuestionBank, LocalQuestionBank


def test_ability_contract():
    catalog = load_ability_catalog()
    assert len(catalog.abilities) == 12
    assert catalog.describe_profile({"A7": False})[0]["possessed"] is False
    with pytest.raises(ValueError):
        catalog.describe_profile({"A13": True})
    with pytest.raises(ValidationError):
        SolveRequest(
            knowledge_point="集合", knowledge_known="false", abilities={"A7": False}
        )
    with pytest.raises(ValidationError):
        SolveRequest(
            question_id="1",
            knowledge_point="集合",
            knowledge_known=True,
            abilities={"A7": False},
        )


def test_local_lookup_guards(tmp_path):
    path = tmp_path / "bank.json"
    item = {
        "question_id": "1",
        "text": "题目",
        "review_status": "needs_review",
        "reference_answer": "SECRET",
        "choices": {},
    }
    quiz = {"quiz_id": "q", "course_id": "c", "title": "exam", "questions": [item]}
    path.write_text(json.dumps({"quiz_records": {"q": quiz}}))
    request = SolveRequest(
        question_id="1", knowledge_known=True, abilities={"A7": False}
    )
    with pytest.raises(ValueError, match="Unreviewed"):
        LocalQuestionBank(path).get(request)
    assert "SECRET" not in LocalQuestionBank(path, True).get(request).model_dump_json()
    item["text"] = "参考答案：SECRET"
    path.write_text(json.dumps({"quiz_records": {"q": quiz}}))
    with pytest.raises(ValueError, match="contamination"):
        LocalQuestionBank(path, True).get(request)
    item["text"] = "题目"
    path.write_text(json.dumps({"quiz_records": {"q": quiz, "other": quiz}}))
    with pytest.raises(ValueError, match="found 2"):
        LocalQuestionBank(path, True).get(request)


def test_generation_and_canvas_answer_isolation():
    def canvas_handler(request):
        assert request.url.path == "/api/v1/courses/c/quizzes/q/questions/1"
        return httpx.Response(
            200,
            json={
                "id": 1,
                "question_text": "题目",
                "answers": [
                    {"id": 2, "text": "选项", "weight": 100, "comments": "SECRET"}
                ],
            },
        )

    bank = CanvasQuestionBank(
        "https://canvas.test",
        "token",
        httpx.Client(transport=httpx.MockTransport(canvas_handler)),
    )
    payloads = []

    def deepseek_handler(request):
        payloads.append(json.loads(request.content))
        assert "SECRET" not in request.content.decode()
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "学生过程，答案为2"},
                    }
                ]
            },
        )

    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(deepseek_handler))
    )
    result = StudentAnswerGenerator(client, bank).generate(
        SolveRequest(
            question_id="1",
            quiz_id="q",
            course_id="c",
            knowledge_known=True,
            abilities={"A7": False},
        )
    )
    assert result["answer"] == "学生过程，答案为2"
    assert payloads[0]["messages"][1]["content"] == "题目"
    assert "response_format" not in payloads[0]
    assert len(payloads) == 1
    assert "weight" not in json.dumps(payloads)


def test_knowledge_point_two_separate_calls():
    responses = iter(
        [{"text": "求2+2", "choices": {}}, {"work": "2+2=4", "final_answer": "4"}]
    )

    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(next(responses))},
                    }
                ]
            },
        )

    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    result = StudentAnswerGenerator(client).generate(
        SolveRequest(
            knowledge_point="加法", knowledge_known=True, abilities={"A7": False}
        )
    )
    assert len(result["api_calls"]) == 2
    assert result["question"]["source"]["kind"] == "generated_from_knowledge_point"


@pytest.mark.parametrize(
    "finish,content", [("length", "{}"), ("stop", "not JSON"), ("stop", '{"work":"x"}')]
)
def test_invalid_output_rejected(finish, content):
    client = DeepSeekClient(
        "test",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"finish_reason": finish, "message": {"content": content}}
                        ]
                    },
                )
            )
        ),
    )
    with pytest.raises(ValueError):
        client.complete([], StudentAnswer)
    assert len(client.calls) == 1
