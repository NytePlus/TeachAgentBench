"""Contract and answer-isolation tests; no live API credentials needed."""

import json

import httpx
import pytest
from pydantic import ValidationError

from tau2.data_construction import (
    DEFAULT_DATA_CONSTRUCTION_MODEL,
    DeepSeekClient,
    SolveRequest,
    StudentAnswerGenerator,
    StudentQueryGenerator,
    StudentQueryRequest,
    load_ability_catalog,
)
from tau2.data_construction.models import StudentAnswer
from tau2.data_construction.questions import CanvasQuestionBank, LocalQuestionBank
from tau2.data_construction.zpd import (
    ZPD_KNOWLEDGE_LEVELS,
    describe_knowledge_scores,
)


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


def test_data_construction_default_model():
    client = DeepSeekClient("test")
    assert DEFAULT_DATA_CONSTRUCTION_MODEL == "deepseek-v4-pro"
    assert client.model == DEFAULT_DATA_CONSTRUCTION_MODEL


@pytest.mark.parametrize(
    "update",
    [
        {"knowledge_scores": {}},
        {"ability_scores": {}},
        {"knowledge_scores": {"集合": 0}},
        {"knowledge_scores": {"集合": 4}},
        {"ability_scores": {"A7": 6}},
        {"ability_scores": {"A7": 2.5}},
        {"ability_scores": {"A7": "2"}},
        {"ability_scores": {"A7": True}},
        {"trait_category": " "},
        {"task": " "},
    ],
)
def test_student_query_request_contract(update):
    payload = {
        "knowledge_scores": {"集合": 3},
        "ability_scores": {"A7": 2},
        "trait_category": "anxious_achiever",
        "task": "向老师询问集合划分题",
    }
    payload.update(update)
    with pytest.raises(ValidationError):
        StudentQueryRequest.model_validate(payload)


def test_zpd_knowledge_levels_are_distinct_and_bilingual():
    assert set(ZPD_KNOWLEDGE_LEVELS) == {1, 2, 3}
    assert len({item["zh"] for item in ZPD_KNOWLEDGE_LEVELS.values()}) == 3
    assert all(item["en"] for item in ZPD_KNOWLEDGE_LEVELS.values())
    profile = describe_knowledge_scores({"集合划分": 1}, "zh")
    assert profile[0]["score"] == 1
    assert "超出当前发展能力范围" in profile[0]["zpd_description"]
    assert "处于最近发展区" in ZPD_KNOWLEDGE_LEVELS[2]["zh"]
    assert "实际发展水平" in ZPD_KNOWLEDGE_LEVELS[3]["zh"]


def test_student_query_generation_uses_complete_profile():
    payloads = []

    def handler(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "老师，我会列关系矩阵，但不太会判断它怎样对应集合划分，可以提示我第一步吗？",
                        },
                    }
                ]
            },
        )

    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    request = StudentQueryRequest(
        knowledge_scores={"等价关系": 2, "集合划分": 1},
        ability_scores={"A1": 4, "A7": 1},
        trait_category="anxious_achiever",
        task="判断一个有限集合上的关系是否为等价关系，并写出对应划分",
        language="zh",
    )
    result = StudentQueryGenerator(client).generate(request)

    assert result["query"].startswith("老师，我会列关系矩阵")
    assert result["request"] == request.model_dump()
    assert result["knowledge_profile"][0]["score"] == 2
    assert [item["id"] for item in result["ability_profile"]] == ["A1", "A7"]
    assert len(result["api_calls"]) == 1
    assert len(payloads) == 1
    assert "response_format" not in payloads[0]
    messages = payloads[0]["messages"]
    scenario = messages[1]["content"]
    assert scenario.startswith("<scenario>\nPersona:")
    assert scenario.endswith("</scenario>")
    assert "Domain: tutoring" in scenario
    assert "Trait category: anxious_achiever" in scenario
    assert "Known info:\n        No independently mastered" in scenario
    assert "Unknown info:\n        集合划分:" in scenario
    assert "处于最近发展区" in scenario
    assert "超出当前发展能力范围" in scenario
    assert f"Task instructions:\n        {request.task}" in scenario
    assert "Knowledge profile (ZPD-grounded):" in scenario
    assert "等价关系: 2/5" not in scenario
    assert "集合划分: 1/5" not in scenario
    assert "A7 分类讨论与完备拆解: 1/5" in scenario
    assert "Description:" in scenario
    with pytest.raises(json.JSONDecodeError):
        json.loads(scenario)


def test_student_query_rejects_unknown_ability_before_api_call():
    client = DeepSeekClient(
        "test",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: pytest.fail("provider must not be called")
            )
        ),
    )
    request = StudentQueryRequest(
        knowledge_scores={"集合": 3},
        ability_scores={"A13": 3},
        trait_category="motivated_novice",
        task="求集合的并集",
    )
    with pytest.raises(ValueError, match="Unknown ability"):
        StudentQueryGenerator(client).generate(request)
    assert client.calls == []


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
