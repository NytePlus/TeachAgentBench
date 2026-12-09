"""Contract and answer-isolation tests; no live API credentials needed."""

import json

import httpx
import pytest
from pydantic import ValidationError

from scripts.build_shanghai_algebra_mock_canvas import convert_question
from scripts.filter_shanghai_algebra_bank import rejected_questions
from tau2.data_construction import (
    DEFAULT_DATA_CONSTRUCTION_MODEL,
    EDUCATION_REQUEST_ADAPTER,
    FIELD_SELECTION_SYSTEM_PROMPT,
    FORMAL_SCENARIOS,
    CriticResult,
    DeepSeekClient,
    EducationDataGenerator,
    SolveRequest,
    StudentAnswerGenerator,
    StudentModelFieldSelection,
    StudentQueryGenerator,
    StudentQueryRequest,
    build_formal_requests,
    construct_students,
    convert_dataset_tasks_to_stage2,
    load_ability_catalog,
    load_education_task_catalog,
    load_knowledge_catalog,
    migrate_legacy_constructions,
    save_generation_to_dataset,
    validate_construction_dataset,
    write_students_to_environment,
)
from tau2.data_construction.measurement import FIVE_LEVEL_LABELS, five_level_label
from tau2.data_construction.measurement.zpd import (
    ZPD_KNOWLEDGE_LEVELS,
    describe_knowledge_scores,
)
from tau2.data_construction.modules.choice_answers import single_correct_choice
from tau2.data_construction.modules.critics import (
    _knowledge_mastery_state,
    _overall_verdict,
)
from tau2.data_construction.modules.models import StudentAnswer
from tau2.data_construction.modules.questions import (
    CanvasQuestionBank,
    LocalQuestionBank,
)
from tau2.data_construction.modules.transcripts import save_generation


def _critic_content(*, verdict="aligned"):
    return json.dumps(
        {
            "evidence": ["observable evidence"],
            "mismatches": [],
            "rationale": "The generated behavior matches the supplied state.",
            "verdict": verdict,
        }
    )


def _teacher_mock_response(body, artifact):
    """Drive one audited student-model tool loop, artifact call, then critic."""
    if body.get("tools"):
        scenario = body["messages"][1]["content"]
        called = [
            call["function"]["name"]
            for message in body["messages"]
            for call in message.get("tool_calls", [])
        ]
        if "Audience: class" in scenario and "list_students" not in called:
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-list",
                                    "type": "function",
                                    "function": {
                                        "name": "list_students",
                                        "arguments": '{"course_id":"SH_G10_S1"}',
                                    },
                                }
                            ],
                        },
                    }
                ]
            }
        if "get_student_model" not in called:
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-student",
                                    "type": "function",
                                    "function": {
                                        "name": "get_student_model",
                                        "arguments": '{"student_id":"student-1"}',
                                    },
                                }
                            ],
                        },
                    }
                ]
            }
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "查阅完成。"},
                }
            ]
        }
    is_artifact = any(
        "Using the tool evidence above" in str(message.get("content") or "")
        for message in body["messages"]
    )
    content = (
        json.dumps(artifact, ensure_ascii=False) if is_artifact else _critic_content()
    )
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}


def _field_selection_content(*, knowledge, abilities):
    return json.dumps(
        {
            "knowledge": [
                {
                    "rationale": f"{name} is required by this task.",
                    "knowledge_point": name,
                }
                for name in knowledge
            ],
            "abilities": [
                {
                    "rationale": f"{ability_id} is required by this task.",
                    "ability_id": ability_id,
                }
                for ability_id in abilities
            ],
        },
        ensure_ascii=False,
    )


def _learning_traits_payload():
    return {
        "global_traits": {
            "concept_acquisition": "Relational",
            "interaction_expectation": "Guided_Regulated",
        },
        "prioritized_traits": {
            "representation_priority": [
                "Semantic_Structural",
                "Syntactic_Surface",
            ],
            "search_strategy_priority": [
                "Means_Ends_Assisted_Forward",
                "Pure_Means_Ends_Backward",
                "Exploratory_Forward",
                "Schema_Driven_Forward",
            ],
        },
    }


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


def test_configured_task_and_knowledge_catalogs_are_complete():
    tasks = load_education_task_catalog()
    knowledge = load_knowledge_catalog()

    assert tasks.scenarios("student") == (
        "student_task_query",
        "student_knowledge_query",
        "student_ppt_query",
    )
    assert tasks.scenarios("teacher") == (
        "teacher_assessment",
        "teacher_lesson_plan",
        "teacher_grading",
        "teacher_personalized_plan",
        "teacher_risk_assessment",
        "teacher_learning_gain",
    )
    assert tasks.formal_cases() == FORMAL_SCENARIOS
    assert {
        audience for task in tasks.teacher_tasks for audience in task.audiences or []
    } == {"individual", "class"}
    assert len(knowledge.knowledge_points) == 23
    assert "集合的概念与表示" in knowledge.names
    assert tuple(FIVE_LEVEL_LABELS.values()) == (
        "very weak",
        "weak",
        "moderate",
        "strong",
        "very strong",
    )
    assert five_level_label(4) == "strong"


def test_bank_filter_deduplicates_reasons_and_only_targets_selected_semester():
    rows = [
        {
            "id": "overlap",
            "curriculum_semester_shanghai": "高一上（沪教必修一）",
            "answer": "",
            "has_image": True,
            "type": "single",
            "options": [],
        },
        {
            "id": "other-semester",
            "curriculum_semester_shanghai": "高一下（沪教必修二）",
            "answer": "",
            "has_image": True,
            "type": "single",
            "options": [],
        },
    ]

    rejected, counts = rejected_questions(rows, "高一上（沪教必修一）")

    assert rejected == {"overlap"}
    assert counts == {
        "answer_missing": 1,
        "image_asset_missing": 1,
        "choice_options_missing": 1,
    }


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("$D$", "D"),
        ("（D）", "D"),
        ("$[-4,0]$", "B"),
        ("$k\\in[-4,0]$", "B"),
        ("ACD", None),
        ("①②③", None),
    ],
)
def test_single_correct_choice_normalizes_only_unambiguous_answers(answer, expected):
    options = [
        {"key": "A", "content": "$\\{-4,0\\}$"},
        {"key": "B", "content": "$[-4,0]$"},
        {"key": "C", "content": "$(-\\infty,0]$"},
        {"key": "D", "content": "$(-\\infty,-4]\\cup[0,+\\infty)$"},
    ]

    assert single_correct_choice(answer, options) == expected


@pytest.mark.parametrize("question_type", ["fill", "answer"])
def test_canvas_conversion_rejects_unanswered_non_choice_questions(question_type):
    question = {
        "id": f"missing-answer-{question_type}",
        "type": question_type,
        "stem": "题目",
        "answer": "",
        "options": [],
        "knowledge_l2": [{"l1": "集合与逻辑", "l2": "集合的概念与表示"}],
    }

    with pytest.raises(ValueError, match="has no reference answer"):
        convert_question(question, "quiz-1")


def test_data_construction_default_model():
    client = DeepSeekClient("test")
    assert DEFAULT_DATA_CONSTRUCTION_MODEL == "deepseek-v4-pro"
    assert client.model == DEFAULT_DATA_CONSTRUCTION_MODEL


def test_structured_client_sends_authoritative_json_schema():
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
                            "content": json.dumps(
                                {"work": "推导过程", "final_answer": "答案"},
                                ensure_ascii=False,
                            )
                        },
                    }
                ]
            },
        )

    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    client.complete(
        [{"role": "system", "content": "Return structured work."}], StudentAnswer
    )

    system = payloads[0]["messages"][0]["content"]
    assert "JSON Schema is authoritative" in system
    assert '"final_answer"' in system
    assert payloads[0]["response_format"] == {"type": "json_object"}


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
        {
            "learning_traits": {
                **_learning_traits_payload(),
                "prioritized_traits": {
                    **_learning_traits_payload()["prioritized_traits"],
                    "representation_priority": [
                        "Semantic_Structural",
                        "Semantic_Structural",
                    ],
                },
            }
        },
        {
            "learning_traits": {
                **_learning_traits_payload(),
                "prioritized_traits": {
                    **_learning_traits_payload()["prioritized_traits"],
                    "search_strategy_priority": [
                        "Means_Ends_Assisted_Forward",
                        "Pure_Means_Ends_Backward",
                        "Exploratory_Forward",
                    ],
                },
            }
        },
        {"task": " "},
    ],
)
def test_student_query_request_contract(update):
    payload = {
        "knowledge_scores": {"集合": 3},
        "ability_scores": {"A7": 2},
        "learning_traits": _learning_traits_payload(),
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


def test_critic_overall_verdict_precedence():
    assert (
        _overall_verdict(
            {
                "knowledge": {"verdict": "aligned"},
                "ability": {"verdict": "aligned"},
            }
        )
        == "aligned"
    )
    assert (
        _overall_verdict(
            {
                "knowledge": {"verdict": "aligned"},
                "ability": {"verdict": "misaligned"},
            }
        )
        == "misaligned"
    )


def test_query_critic_collapses_zpd_to_binary_mastery():
    state = _knowledge_mastery_state(
        [
            {"knowledge_point": "知识点一", "score": 1},
            {"knowledge_point": "知识点二", "score": 2},
            {"knowledge_point": "知识点三", "score": 3},
        ]
    )
    assert state.splitlines() == [
        "知识点一: 未掌握",
        "知识点二: 未掌握",
        "知识点三: 掌握",
    ]


def test_critic_result_places_analysis_before_verdict():
    assert list(CriticResult.model_json_schema()["properties"]) == [
        "evidence",
        "mismatches",
        "rationale",
        "verdict",
    ]


@pytest.mark.parametrize(
    "payload,error",
    [
        (
            {
                "evidence": ["学生表现出困难"],
                "mismatches": [],
                "rationale": "理由支持对齐。",
                "verdict": "misaligned",
            },
            "misaligned requires at least one explicit mismatch",
        ),
        (
            {
                "evidence": [],
                "mismatches": [],
                "rationale": "没有提供支持证据。",
                "verdict": "aligned",
            },
            "aligned requires supporting evidence",
        ),
    ],
)
def test_critic_result_rejects_structural_verdict_contradictions(payload, error):
    with pytest.raises(ValidationError, match=error):
        CriticResult.model_validate(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {
            "evidence": ["支持证据"],
            "mismatches": [],
            "rationale": "证据支持状态。",
            "verdict": "aligned",
        },
        {
            "evidence": ["观察到的行为"],
            "mismatches": ["与状态明确矛盾"],
            "rationale": "存在明确矛盾。",
            "verdict": "misaligned",
        },
    ],
)
def test_critic_result_accepts_consistent_structures(payload):
    assert CriticResult.model_validate(payload).verdict == payload["verdict"]


def test_critic_result_rejects_insufficient_evidence_verdict():
    with pytest.raises(
        ValidationError, match="Input should be 'aligned' or 'misaligned'"
    ):
        CriticResult.model_validate(
            {
                "evidence": [],
                "mismatches": [],
                "rationale": "没有足够信息。",
                "verdict": "insufficient_evidence",
            }
        )


def test_student_query_generation_uses_complete_profile():
    payloads = []

    def handler(request):
        payload = json.loads(request.content)
        payloads.append(payload)
        system = payload["messages"][0]["content"]
        if "student-model field selector" in system:
            content = _field_selection_content(
                knowledge=["等价关系", "集合划分"], abilities=["A7"]
            )
        elif "response_format" in payload:
            content = _critic_content()
        else:
            content = "老师，我会检查关系性质，但不太会判断它怎样对应集合划分，可以提示我第一步吗？"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": content,
                        },
                    }
                ]
            },
        )

    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    request = StudentQueryRequest(
        knowledge_scores={"等价关系": 2, "集合划分": 1, "指数函数": 3},
        ability_scores={"A1": 4, "A7": 1},
        learning_traits=_learning_traits_payload(),
        task="判断一个有限集合上的关系是否为等价关系，并写出对应划分",
        language="zh",
    )
    result = StudentQueryGenerator(client).generate(request)

    assert result["schema_version"] == "1.4"
    assert result["query"].startswith("老师，我会检查关系性质")
    assert result["request"] == request.model_dump()
    assert result["knowledge_profile"][0]["score"] == 2
    assert [item["id"] for item in result["ability_profile"]] == ["A7"]
    assert [item["score"] for item in result["ability_profile"]] == [1]
    assert result["field_selection"]["discarded_knowledge_points"] == ["指数函数"]
    assert result["field_selection"]["discarded_ability_ids"] == ["A1"]
    assert result["critics"]["overall_verdict"] == "aligned"
    assert set(result["critics"]) == {
        "overall_verdict",
        "knowledge",
        "ability",
        "trait",
    }
    assert len(result["api_calls"]) == 5
    assert len(payloads) == 5
    selector_input = payloads[0]["messages"][1]["content"]
    assert "等价关系" in selector_input
    assert "集合划分" in selector_input
    assert "指数函数" in selector_input
    assert "Ability ID: A1" in selector_input
    assert "Name: 表征转换与数形结合" in selector_input
    assert "Ability ID: A7" in selector_input
    assert "Name: 分类讨论与完备拆解" in selector_input
    assert "Learning-and-thinking traits" not in selector_input
    assert "Relational - 关系理解型" not in selector_input
    assert "2/5" not in selector_input
    assert "very weak" not in selector_input
    messages = payloads[1]["messages"]
    scenario = messages[1]["content"]
    assert scenario.startswith("<scenario>\nPersona:")
    assert scenario.endswith("</scenario>")
    assert "Domain: tutoring" in scenario
    assert "概念习得倾向:" in scenario
    assert "Relational - 关系理解型" in scenario
    assert "问题表征倾向优先级:" in scenario
    assert "1. Semantic_Structural - 语义结构型" in scenario
    assert "解题搜索路径优先级:" in scenario
    assert "1. Means_Ends_Assisted_Forward - 手段-目的辅助正推" in scenario
    assert "教学交互预期:" in scenario
    assert "Guided_Regulated - 启发脚手架型" in scenario
    assert "可观察行为:" in scenario
    assert "Known info:\n        No independently mastered" in scenario
    assert "Unknown info:\n        集合划分:" in scenario
    assert "处于最近发展区" in scenario
    assert "超出当前发展能力范围" in scenario
    assert (
        "等价关系: 处于最近发展区：尚不能独立完成，但在成人或更有能力同伴提供适当示例、提示、追问或分步支架时，可以理解并完成。"
        in scenario
    )
    assert (
        "集合划分: 超出当前发展能力范围：尚未具备必要的前置理解，无法独立处理该知识点；即使给予明确示例、分步支架，也很难正确推进。"
        in scenario
    )
    assert "ZPD interpretation:" not in scenario
    assert "分步提示和持续支架" not in scenario
    assert f"Task instructions:\n        {request.task}" in scenario
    assert "Knowledge profile (ZPD-grounded):" in scenario
    assert "等价关系: 2/5" not in scenario
    assert "集合划分: 1/5" not in scenario
    assert (
        "Ability score scale: very weak, weak, moderate, strong, very strong"
        in scenario
    )
    assert "A1 表征转换与数形结合: strong" not in scenario
    assert "A7 分类讨论与完备拆解: very weak" in scenario
    assert "A1 表征转换与数形结合: 4/5" not in scenario
    assert "A7 分类讨论与完备拆解: 1/5" not in scenario
    assert "Description:" in scenario
    with pytest.raises(json.JSONDecodeError):
        json.loads(scenario)
    critic_inputs = [payload["messages"][1]["content"] for payload in payloads[2:]]
    critic_output_contract = payloads[2]["messages"][0]["content"]
    assert critic_output_contract.index(
        "evidence (array"
    ) < critic_output_contract.index("verdict (one of")
    assert "Write the verdict last, after the rationale" in critic_output_contract
    assert "Knowledge mastery state (binary; no ZPD scores)" in critic_inputs[0]
    assert "等价关系: 未掌握" in critic_inputs[0]
    assert "集合划分: 未掌握" in critic_inputs[0]
    assert "处于最近发展区" not in critic_inputs[0]
    assert "超出当前发展能力范围" not in critic_inputs[0]
    assert "Ability state:" not in critic_inputs[0]
    assert "Learning and thinking trait profile:" not in critic_inputs[0]
    assert "Ability state:" in critic_inputs[1]
    assert "A1 表征转换与数形结合: strong" not in critic_inputs[1]
    assert "A7 分类讨论与完备拆解: very weak" in critic_inputs[1]
    assert "/5" not in critic_inputs[1]
    assert "Knowledge mastery state" not in critic_inputs[1]
    assert "Learning and thinking trait profile:" not in critic_inputs[1]
    ability_critic_system = payloads[3]["messages"][0]["content"]
    assert "Judge alignment only for those task-relevant abilities" in (
        ability_critic_system
    )
    assert "absence of evidence for an irrelevant" in ability_critic_system
    assert "Learning and thinking trait profile:" in critic_inputs[2]
    assert "关系理解型" in critic_inputs[2]
    assert "启发脚手架型" in critic_inputs[2]
    assert "A7 分类讨论与完备拆解" not in critic_inputs[2]
    assert "Knowledge mastery state" not in critic_inputs[2]
    assert all(
        payload["response_format"] == {"type": "json_object"}
        for payload in payloads[2:]
    )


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
        learning_traits=_learning_traits_payload(),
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
        payload = json.loads(request.content)
        payloads.append(payload)
        assert "SECRET" not in request.content.decode()
        content = (
            _critic_content() if "response_format" in payload else "学生过程，答案为2"
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": content},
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
    assert len(payloads) == 3
    assert result["critics"]["overall_verdict"] == "aligned"
    assert "Knowledge-mastery state:" in payloads[1]["messages"][1]["content"]
    assert "Ability deficits:" not in payloads[1]["messages"][1]["content"]
    assert "Ability deficits:" in payloads[2]["messages"][1]["content"]
    assert "Knowledge-mastery state:" not in payloads[2]["messages"][1]["content"]
    assert "weight" not in json.dumps(payloads)


def test_knowledge_point_generation_then_answer_critics():
    def handler(request):
        payload = json.loads(request.content)
        system = payload["messages"][0]["content"]
        if system.startswith("Create one self-contained"):
            content = json.dumps({"text": "求2+2", "choices": {}})
        elif "response_format" in payload:
            content = _critic_content()
        else:
            content = "2+2=5，答案为5"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": content},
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
    assert len(result["api_calls"]) == 4
    assert result["question"]["source"]["kind"] == "generated_from_knowledge_point"
    assert set(result["critics"]) == {
        "overall_verdict",
        "knowledge",
        "ability_deficits",
    }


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


def test_save_generation_writes_separate_critic_transcript(tmp_path):
    output = tmp_path / "result.json"
    result = {
        "query": "请提示我第一步。",
        "critics": {
            "overall_verdict": "misaligned",
            "knowledge": {
                "verdict": "misaligned",
                "rationale": "需要更多知识状态证据。",
                "evidence": [],
                "mismatches": ["未体现最近发展区。"],
            },
            "trait": {
                "verdict": "aligned",
                "rationale": "语气符合。",
                "evidence": ["请求提示"],
                "mismatches": [],
            },
        },
        "api_calls": [],
    }

    save_generation(result, output)

    assert output.exists()
    assert output.with_suffix(".txt").exists()
    critic_path = output.with_suffix(".critics.txt")
    critic_text = critic_path.read_text()
    assert "overall_verdict: misaligned" in critic_text
    assert "[knowledge]" in critic_text
    assert "- 未体现最近发展区。" in critic_text
    assert "[trait]" in critic_text
    with pytest.raises(FileExistsError):
        save_generation(result, output)


def test_save_generation_to_dataset_writes_normalized_package(tmp_path):
    result = {
        "schema_version": "1.4",
        "created_at": "2026-12-08T00:00:00+00:00",
        "request": {
            "scenario": "student_task_query",
            "task": "判断一个关系是否为等价关系",
            "knowledge_scores": {"等价关系": 2},
            "ability_scores": {"A7": 1},
            "learning_traits": {"category": "test"},
        },
        "query": "老师，我不确定传递性有没有检查完整。",
        "critics": {
            "overall_verdict": "aligned",
            "knowledge": {
                "verdict": "aligned",
                "rationale": "体现了尚未掌握。",
                "evidence": ["不确定"],
                "mismatches": [],
            },
        },
        "api_calls": [],
    }

    task = save_generation_to_dataset(result, tmp_path, "query-001")

    assert task.id == "query-001"
    assert task.task_type == "student_task_query"
    assert task.user_scenario.instructions.task_instructions == result["query"]
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "schemas/task.schema.json").exists()
    assert (tmp_path / "artifacts/generations/query-001/result.json").exists()
    records = json.loads((tmp_path / "tasks/student_queries.json").read_text())
    assert len(records) == 1
    task = records[0]
    assert task["id"] == "query-001"
    assert task["task_type"] == "student_task_query"
    assert task["user_scenario"]["instructions"]["task_instructions"] == result["query"]
    assert task["evaluation_criteria"]["reward_basis"] == ["NL_ASSERTION"]
    assert "audit" not in task
    assert "output" not in task
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["collections"]["student_queries"]["num_records"] == 1
    assert manifest["fixtures"] == {}
    assert validate_construction_dataset(tmp_path) == {
        "collections": 1,
        "records": 1,
        "fixtures": 0,
    }
    with pytest.raises(FileExistsError):
        save_generation_to_dataset(result, tmp_path, "query-001")

    records[0]["user_scenario"]["instructions"]["task_instructions"] = "tampered"
    (tmp_path / "tasks/student_queries.json").write_text(json.dumps(records))
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_construction_dataset(tmp_path)


def test_convert_dataset_tasks_to_stage2_and_remove_null_fields(tmp_path):
    result = {
        "created_at": "2026-12-08T00:00:00+00:00",
        "request": {"scenario": "student_task_query", "task": "求集合交集"},
        "query": "老师，我该从哪里开始？",
        "api_calls": [],
    }
    task = save_generation_to_dataset(result, tmp_path, "query-stage2")
    collection = tmp_path / "tasks/student_queries.json"
    collection.write_text(
        json.dumps([task.model_dump()], ensure_ascii=False), encoding="utf-8"
    )
    stage = tmp_path / "tasks/stage2_teaching_workflows.json"
    stage.write_text(
        json.dumps(
            [
                {
                    "id": "existing-stage2",
                    "task_type": None,
                    "description": None,
                    "user_scenario": {
                        "persona": "教师",
                        "instructions": {
                            "domain": "edu_agent",
                            "reason_for_call": "测试",
                            "known_info": None,
                            "task_instructions": "完成任务",
                            "student_model": None,
                        },
                    },
                    "evaluation_criteria": {
                        "actions": None,
                        "nl_assertions": ["完成任务"],
                        "reward_basis": ["NL_ASSERTION"],
                    },
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["stages"] = {
        "stage2_teaching_workflows": {
            "path": "tasks/stage2_teaching_workflows.json",
            "num_tasks": 1,
            "sha256": "0" * 64,
        }
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    obsolete = tmp_path / "schemas/construction-record.schema.json"
    obsolete.write_text("{}", encoding="utf-8")

    summary = convert_dataset_tasks_to_stage2(tmp_path)

    converted = json.loads(collection.read_text())[0]
    normalized_stage = json.loads(stage.read_text())[0]
    assert summary == {"converted": 1, "normalized": 1}
    assert set(converted) >= {
        "id",
        "task_type",
        "description",
        "user_scenario",
        "evaluation_criteria",
    }
    assert "request" not in converted
    assert "output" not in converted
    assert normalized_stage == {
        "id": "existing-stage2",
        "user_scenario": {
            "persona": "教师",
            "instructions": {
                "domain": "edu_agent",
                "reason_for_call": "测试",
                "task_instructions": "完成任务",
            },
        },
        "evaluation_criteria": {
            "nl_assertions": ["完成任务"],
            "reward_basis": ["NL_ASSERTION"],
        },
    }
    assert not obsolete.exists()


def test_migrate_legacy_constructions_packages_samples_and_fixture(tmp_path):
    legacy_queries = tmp_path / "data-construction"
    legacy_answers = tmp_path / "student-construction-20261202"
    fixture = legacy_queries / "shanghai-algebra-mock-canvas-gaoyi1"
    fixture.mkdir(parents=True)
    legacy_answers.mkdir()
    (fixture / "environment_db.json").write_text('{"courses": {}}\n')
    (fixture / "conversion-report.json").write_text('{"questions": 2}\n')
    (legacy_queries / "batch.json").write_text(
        json.dumps(
            {
                "started_at": "2026-12-05T00:00:00+00:00",
                "results": [
                    {
                        "status": "success",
                        "task_id": "AD-01",
                        "randomized_request": {
                            "scenario": "student_task_query",
                            "task": "题目",
                        },
                        "query": "老师，这一步怎么做？",
                    },
                    {
                        "status": "success",
                        "task_id": "S0-01",
                        "randomized_request": {
                            "scenario": "student_task_query",
                            "task": "已删除的 Stage 0 题目",
                        },
                        "query": "这条记录不应进入候选集合。",
                    },
                ],
            },
            ensure_ascii=False,
        )
    )
    (legacy_answers / "result.json").write_text(
        json.dumps(
            {
                "created_at": "2026-12-02T00:00:00+00:00",
                "request": {"question_id": "q1"},
                "question": {"id": "q1", "text": "题目正文"},
                "answer": "错误答案",
            },
            ensure_ascii=False,
        )
    )

    summary = migrate_legacy_constructions(tmp_path)

    assert summary["migrated_records"] == 2
    assert summary["pruned_records"] == 0
    assert not legacy_queries.exists()
    assert not legacy_answers.exists()
    assert (tmp_path / "artifacts/legacy/data-construction/batch.json").exists()
    assert (tmp_path / "fixtures/mock_lms/environment_db.json").exists()
    queries = json.loads((tmp_path / "tasks/student_queries.json").read_text())
    answers = json.loads((tmp_path / "tasks/student_answers.json").read_text())
    assert queries[0]["description"]["notes"] == "source_task_id: AD-01"
    assert (
        "学生作答：\n错误答案"
        in answers[0]["user_scenario"]["instructions"]["task_instructions"]
    )
    assert (
        '"id": "q1"' in answers[0]["user_scenario"]["instructions"]["task_instructions"]
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["fixtures"]["mock_lms"] == ("fixtures/mock_lms/environment_db.json")

    removed_stage_record = dict(queries[0])
    removed_stage_record["id"] = "legacy-stage0-record"
    removed_stage_record["description"] = {
        **removed_stage_record["description"],
        "notes": "source_task_id: S0-99",
    }
    (tmp_path / "tasks/student_queries.json").write_text(
        json.dumps([*queries, removed_stage_record], ensure_ascii=False)
    )
    rerun = migrate_legacy_constructions(tmp_path)
    assert rerun["pruned_records"] == 1
    remaining = json.loads((tmp_path / "tasks/student_queries.json").read_text())
    assert all(
        not (item.get("source_task_id") or "").startswith("S0-") for item in remaining
    )


def _assert_student_query_pipeline_output_consistency(tmp_path):
    """Five identical mocked runs must produce one stable semantic signature."""
    payloads = []

    def handler(http_request):
        body = json.loads(http_request.content)
        payloads.append(body)
        system = body["messages"][0]["content"]
        if "student-model field selector" in system:
            content = _field_selection_content(knowledge=["等价关系"], abilities=["A7"])
        elif "response_format" in body:
            content = _critic_content()
        else:
            content = "老师，我不确定传递性是否检查完整，能提示我下一步吗？"
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}]
            },
        )

    request = StudentQueryRequest(
        knowledge_scores={"等价关系": 2, "集合划分": 1},
        ability_scores={"A1": 4, "A7": 1},
        learning_traits=_learning_traits_payload(),
        task="判断一个关系是否为等价关系，并写出对应的集合划分",
        language="zh",
    )
    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    generator = StudentQueryGenerator(client)
    dataset_root = tmp_path / "constructions"
    stable_results = []
    critic_signatures = []

    for run_index in range(5):
        result = generator.generate(request)
        task = save_generation_to_dataset(
            result, dataset_root, f"consistency-run-{run_index + 1}"
        )
        normalized_task = task.model_dump(mode="json", exclude_none=True)
        normalized_task.pop("id")
        stable_results.append(
            {
                "request": result["request"],
                "field_selection": result["field_selection"],
                "query": result["query"],
                "knowledge_profile": result["knowledge_profile"],
                "ability_profile": result["ability_profile"],
                "critics": result["critics"],
                "normalized_task": normalized_task,
            }
        )
        critic_signatures.append(
            {
                name: judgment["verdict"]
                for name, judgment in result["critics"].items()
                if name != "overall_verdict"
            }
            | {"overall_verdict": result["critics"]["overall_verdict"]}
        )

    first = stable_results[0]
    exact_matches = sum(item == first for item in stable_results)
    first_critic_signature = critic_signatures[0]
    critic_matches = sum(item == first_critic_signature for item in critic_signatures)
    validation = validate_construction_dataset(dataset_root)
    report = {
        "method": {
            "runs": 5,
            "transport": "httpx.MockTransport",
            "live_api": False,
            "pipeline": [
                "field_selection",
                "query_generation",
                "knowledge_critic",
                "ability_critic",
                "trait_critic",
                "dataset_packaging",
            ],
            "volatile_fields_excluded": ["created_at", "record_id", "audit_paths"],
        },
        "result": {
            "exact_semantic_matches_to_first": exact_matches,
            "critic_signature_matches_to_first": critic_matches,
            "dataset_validation": validation,
            "api_calls": len(payloads),
        },
        "critic_signatures": critic_signatures,
    }
    report_path = tmp_path / "consistency-evaluation.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    assert exact_matches == 5
    assert critic_matches == 5
    assert len(payloads) == 25
    assert validation == {"collections": 1, "records": 5, "fixtures": 0}
    assert report_path.exists()
    assert not (tmp_path / "data" / "constructions").exists()


def _assert_construction_output_contract_is_consistent_across_kinds(tmp_path):
    """Query, answer, and teacher outputs must share one normalized record shape."""
    dataset_root = tmp_path / "constructions"
    results = {
        "query-001": {
            "created_at": "2026-12-08T00:00:00+00:00",
            "request": {
                "scenario": "student_task_query",
                "task": "判断关系是否为等价关系",
            },
            "query": "老师，我应该怎样检查传递性？",
            "api_calls": [],
        },
        "answer-001": {
            "created_at": "2026-12-08T00:00:00+00:00",
            "request": {"question_id": "q1"},
            "question": {"id": "q1", "text": "求解方程"},
            "answer": "学生的错误解答",
            "api_calls": [],
        },
        "teacher-001": {
            "created_at": "2026-12-08T00:00:00+00:00",
            "request": {
                "scenario": "teacher_lesson_plan",
                "topic": "等价关系",
            },
            "artifact": {"title": "等价关系教案"},
            "api_calls": [],
        },
    }
    for record_id, result in results.items():
        save_generation_to_dataset(result, dataset_root, record_id)

    records = []
    for path in sorted((dataset_root / "tasks").glob("*.json")):
        records.extend(json.loads(path.read_text(encoding="utf-8")))
    key_signatures = [sorted(record) for record in records]
    teacher_record = next(
        record for record in records if record["task_type"] == "teacher_lesson_plan"
    )
    assert "student_model" not in teacher_record["user_scenario"]["instructions"]
    validation = validate_construction_dataset(dataset_root)
    report = {
        "method": {
            "record_kinds": [
                "student_query",
                "student_answer",
                "teacher_artifact",
            ],
            "comparison": "exact normalized top-level key set",
            "live_api": False,
        },
        "result": {
            "all_key_signatures_equal": all(
                signature == key_signatures[0] for signature in key_signatures
            ),
            "record_keys": key_signatures[0],
            "dataset_validation": validation,
        },
    }
    report_path = tmp_path / "output-contract-evaluation.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    assert len(records) == 3
    assert report["result"]["all_key_signatures_equal"]
    assert validation == {"collections": 3, "records": 3, "fixtures": 0}
    assert report_path.exists()


def _learner_payload():
    return {
        "learner_id": "student-1",
        "knowledge_scores": {"一元二次方程": 2},
        "ability_scores": {"A3": 3, "A12": 2},
        "learning_traits": _learning_traits_payload(),
    }


def _minimal_gaoyi_environment():
    return {
        "students": {},
        "sessions": {},
        "assignments": {},
        "enrollments": {},
        "assignment_records": {},
        "quiz_records": {
            "quiz-1": {
                "quiz_id": "quiz-1",
                "course_id": "SH_G10_S1",
                "title": "集合练习",
                "questions": [
                    {
                        "question_id": "q-1",
                        "text": "已知 A={1,2}，求 A 的子集个数。",
                        "choices": {},
                        "reference_answer": "4",
                        "reference_analysis": "含两个元素的集合有 2² 个子集。",
                        "knowledge_points": ["集合的概念与表示"],
                        "assets": [],
                    }
                ],
            }
        },
        "slide_outlines": {
            "SH_G10_S1": {
                "course_id": "SH_G10_S1",
                "course_name": "上海高中数学高一上册",
                "total_weeks": 0,
                "weeks": [],
            }
        },
    }


def _teacher_environment():
    profile = _learner_payload()
    student_id = profile.pop("learner_id")
    database = _minimal_gaoyi_environment()
    database["students"] = {
        student_id: {
            "student_id": student_id,
            "name": "测试学生",
            "student_model": {"learner_id": student_id, **profile},
        }
    }
    database["enrollments"] = {
        "enrollment-1": {
            "student_id": student_id,
            "course_id": "SH_G10_S1",
            "enrollment_state": "active",
        }
    }
    return database


def test_rule_based_student_constructor_is_seeded_and_complete(tmp_path):
    database = _minimal_gaoyi_environment()
    first = construct_students(database, count=3, seed=17)
    second = construct_students(database, count=3, seed=17)

    assert [student.model_dump() for student in first] == [
        student.model_dump() for student in second
    ]
    assert len({student.student_id for student in first}) == 3
    for student in first:
        profile = student.student_model
        assert set(profile.knowledge_scores) == {"集合的概念与表示"}
        assert set(profile.ability_scores) == {f"A{i}" for i in range(1, 13)}
        assert all(1 <= score <= 3 for score in profile.knowledge_scores.values())
        assert all(1 <= score <= 5 for score in profile.ability_scores.values())

    environment = tmp_path / "environment_db.json"
    environment.write_text(json.dumps(database, ensure_ascii=False), encoding="utf-8")
    written = write_students_to_environment(environment, count=3, seed=17)
    payload = json.loads(environment.read_text(encoding="utf-8"))
    assert set(payload["students"]) == {student.student_id for student in written}
    assert len(payload["enrollments"]) == 3


def test_formal_request_matrix_covers_every_scenario_with_a_constructed_student():
    database = _minimal_gaoyi_environment()
    students = construct_students(database, count=3, seed=17)
    database["students"] = {
        student.student_id: student.model_dump() for student in students
    }
    database["enrollments"] = {
        f"enrollment-{student.student_id}": {
            "student_id": student.student_id,
            "course_id": "SH_G10_S1",
            "enrollment_state": "active",
        }
        for student in students
    }

    requests = build_formal_requests(database, seed=23)

    assert tuple(scenario for scenario, _, _ in requests) == FORMAL_SCENARIOS
    assert len(requests) == 13
    student_ids = set(database["students"])
    for case_id, student_id, request in requests:
        if case_id.endswith("_class"):
            assert student_id is None
            assert request.audience == "class"
            assert request.student_id is None
        else:
            assert student_id in student_ids
            if case_id.startswith("teacher_"):
                assert request.audience == "individual"
                assert request.student_id == student_id
        if case_id.startswith("teacher_"):
            assert not {
                "learners",
                "learner",
                "before",
                "after",
            }.intersection(request.model_dump())


@pytest.mark.parametrize(
    "payload,expected_type",
    [
        (
            {
                "scenario": "teacher_assessment",
                "audience": "individual",
                "course_id": "SH_G10_S1",
                "student_id": "student-1",
                "assessment_type": "practice",
                "subject": "数学",
                "scope": "一元二次方程",
                "item_count": 2,
                "duration_minutes": 20,
                "difficulty_target": 3,
                "knowledge_points": ["一元二次方程"],
                "ability_targets": ["A3", "A12"],
                "bloom_levels": ["apply", "analyze"],
            },
            "TeacherAssessmentRequest",
        ),
        (
            {
                "scenario": "teacher_lesson_plan",
                "audience": "class",
                "course_id": "SH_G10_S1",
                "subject": "数学",
                "topic": "配方法",
                "duration_minutes": 45,
                "learning_objectives": ["能用配方法解方程"],
            },
            "TeacherLessonPlanRequest",
        ),
        (
            {
                "scenario": "teacher_grading",
                "audience": "individual",
                "course_id": "SH_G10_S1",
                "student_id": "student-1",
                "assignment": "解 x²-1=0",
                "student_submission": "x=1",
                "reference_answer": "x=1 或 x=-1",
                "rubric": "两根各 5 分",
                "max_score": 10,
                "knowledge_points": ["一元二次方程"],
            },
            "TeacherGradingRequest",
        ),
        (
            {
                "scenario": "teacher_personalized_plan",
                "audience": "individual",
                "course_id": "SH_G10_S1",
                "student_id": "student-1",
                "subject": "数学",
                "goal": "pass",
                "time_horizon_weeks": 4,
                "weekly_minutes": 180,
            },
            "TeacherPersonalizedPlanRequest",
        ),
        (
            {
                "scenario": "teacher_risk_assessment",
                "audience": "individual",
                "course_id": "SH_G10_S1",
                "student_id": "student-1",
                "subject": "数学",
                "observed_evidence": ["连续三次漏写负根"],
            },
            "TeacherRiskRequest",
        ),
        (
            {
                "scenario": "teacher_learning_gain",
                "audience": "class",
                "course_id": "SH_G10_S1",
                "subject": "数学",
                "observed_evidence": ["后测能独立完成两道迁移题"],
            },
            "TeacherLearningGainRequest",
        ),
        (
            {
                "scenario": "student_task_query",
                **{
                    key: value
                    for key, value in _learner_payload().items()
                    if key != "learner_id"
                },
                "task": "解 x²-1=0",
                "student_work": "我只得到 x=1",
                "query_style": "request_check",
            },
            "StudentTaskQueryRequest",
        ),
        (
            {
                "scenario": "student_knowledge_query",
                **{
                    key: value
                    for key, value in _learner_payload().items()
                    if key != "learner_id"
                },
                "knowledge_point": "一元二次方程",
                "specific_difficulty": "不理解为什么会有两个根",
                "query_style": "request_explanation",
            },
            "StudentKnowledgeQueryRequest",
        ),
        (
            {
                "scenario": "student_ppt_query",
                **{
                    key: value
                    for key, value in _learner_payload().items()
                    if key != "learner_id"
                },
                "presentation_title": "配方法",
                "slide_number": 4,
                "slide_content": "x²+6x=(x+3)²-9",
                "specific_difficulty": "不理解为什么要减9",
                "query_style": "request_hint",
            },
            "StudentPPTQueryRequest",
        ),
    ],
)
def test_complete_education_request_matrix(payload, expected_type):
    request = EDUCATION_REQUEST_ADAPTER.validate_python(payload)
    assert type(request).__name__ == expected_type


def test_teacher_assessment_generation_and_quality_critic():
    payloads = []
    artifact = {
        "title": "一元二次方程练习",
        "instructions": "写出过程。",
        "items": [
            {
                "item_id": "1",
                "question_type": "multiple_choice",
                "prompt": "方程 x²-1=0 的解是？",
                "options": ["x=1", "x=-1", "x=±1"],
                "correct_answer": "x=±1",
                "solution": "因式分解为 (x-1)(x+1)=0。",
                "difficulty": 3,
                "zpd_alignment": "within",
                "knowledge_points": ["一元二次方程"],
                "bloom_level": "apply",
                "ability_targets": ["A3"],
                "distractors": [
                    {"text": "x=1", "misconception": "只保留一个根"},
                    {"text": "x=-1", "misconception": "只保留一个根"},
                ],
            },
            {
                "item_id": "2",
                "question_type": "worked_response",
                "prompt": "比较两种解法并判断哪种更便于验算。",
                "options": [],
                "correct_answer": "因式分解更直接。",
                "solution": "比较步骤并代回检查。",
                "difficulty": 3,
                "zpd_alignment": "within",
                "knowledge_points": ["一元二次方程"],
                "bloom_level": "analyze",
                "ability_targets": ["A12"],
                "distractors": [],
            },
        ],
        "coverage_summary": "覆盖应用、分析及两个目标能力。",
    }

    def handler(http_request):
        body = json.loads(http_request.content)
        payloads.append(body)
        return httpx.Response(200, json=_teacher_mock_response(body, artifact))

    request = EDUCATION_REQUEST_ADAPTER.validate_python(
        {
            "scenario": "teacher_assessment",
            "audience": "individual",
            "course_id": "SH_G10_S1",
            "student_id": "student-1",
            "assessment_type": "practice",
            "subject": "数学",
            "scope": "一元二次方程",
            "item_count": 2,
            "duration_minutes": 20,
            "difficulty_target": 3,
            "knowledge_points": ["一元二次方程"],
            "ability_targets": ["A3", "A12"],
            "bloom_levels": ["apply", "analyze"],
        }
    )
    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    result = EducationDataGenerator(
        client, environment_db=_teacher_environment()
    ).generate(request)

    assert result["artifact"]["items"][0]["correct_answer"] == "x=±1"
    assert result["critics"]["overall_verdict"] == "aligned"
    assert len(result["api_calls"]) == 4
    assert payloads[2]["max_tokens"] == 16384
    scenario = payloads[0]["messages"][1]["content"]
    assert scenario.startswith("<education_construction>")
    assert "Student Id: student-1" in scenario
    assert "处于最近发展区" not in scenario
    assert payloads[0]["tools"][1]["function"]["name"] == "get_student_model"


@pytest.mark.parametrize(
    "request_payload,artifact",
    [
        (
            {
                "scenario": "teacher_lesson_plan",
                "audience": "class",
                "course_id": "SH_G10_S1",
                "subject": "数学",
                "topic": "配方法",
                "duration_minutes": 45,
                "learning_objectives": ["能用配方法解方程"],
            },
            {
                "title": "配方法",
                "objectives": ["完成平方"],
                "concept_explanation": "通过加减同一个数形成完全平方。",
                "worked_examples": ["x²+6x+5=0 的完整演算"],
                "prerequisite_repair": ["复习完全平方公式"],
                "review_plan": ["次日检索练习"],
                "segments": [
                    {
                        "minutes": 45,
                        "objective": "理解并应用配方法",
                        "teacher_actions": ["示范后逐步撤除支架"],
                        "learner_actions": ["完成例题并解释加减项"],
                        "checks_for_understanding": ["解释为什么要同时减9"],
                        "cognitive_load_notes": "一次只引入一个变换。",
                    }
                ],
                "exit_check": "独立完成一道迁移题。",
            },
        ),
        (
            {
                "scenario": "teacher_grading",
                "audience": "individual",
                "course_id": "SH_G10_S1",
                "student_id": "student-1",
                "assignment": "解 x²-1=0",
                "student_submission": "x=1",
                "reference_answer": "x=1 或 x=-1",
                "rubric": "两根各 5 分",
                "max_score": 10,
                "knowledge_points": ["一元二次方程"],
            },
            {
                "score": 5,
                "max_score": 10,
                "correctness_analysis": "只写出了一个根。",
                "rubric_breakdown": ["正根 5 分；负根缺失 0 分"],
                "misconceptions": ["忽略负根"],
                "ability_evidence": [],
                "feedback_to_student": "因式分解后要分别令两个因式为零。",
                "next_steps": ["补做含两个实根的题目"],
            },
        ),
        (
            {
                "scenario": "teacher_personalized_plan",
                "audience": "individual",
                "course_id": "SH_G10_S1",
                "student_id": "student-1",
                "subject": "数学",
                "goal": "pass",
                "time_horizon_weeks": 4,
                "weekly_minutes": 180,
            },
            {
                "diagnosis": "基础概念位于最近发展区。",
                "goal_interpretation": "优先达到核心题稳定得分。",
                "phases": [
                    {
                        "weeks": "1-4",
                        "objectives": ["掌握三种基本解法"],
                        "activities": ["每周三次间隔练习"],
                        "success_criteria": ["核心题正确率达到80%"],
                    }
                ],
                "assessment_schedule": ["每周末小测"],
                "adaptation_rules": ["连续两次达标后提高迁移难度"],
            },
        ),
        (
            {
                "scenario": "teacher_risk_assessment",
                "audience": "individual",
                "course_id": "SH_G10_S1",
                "student_id": "student-1",
                "subject": "数学",
                "observed_evidence": ["连续三次漏写负根"],
            },
            {
                "overall_level": "medium",
                "risks": [
                    {
                        "risk": "重复遗漏多解",
                        "severity": "medium",
                        "evidence": ["连续三次漏写负根"],
                        "action": "加入解的个数检查清单",
                    }
                ],
                "protective_factors": ["愿意验算"],
                "monitoring_plan": ["记录未来四次多解题表现"],
                "limitations": ["证据仅来自三次作业"],
            },
        ),
        (
            {
                "scenario": "teacher_learning_gain",
                "audience": "class",
                "course_id": "SH_G10_S1",
                "subject": "数学",
                "observed_evidence": ["后测能独立完成两道迁移题"],
            },
            {
                "knowledge_changes": ["从需支架提升为可独立完成"],
                "ability_changes": ["现有证据不足以确认能力等级变化"],
                "evidence": ["后测能独立完成两道迁移题"],
                "overall_assessment": "观察到知识掌握提升。",
                "attribution_caveats": ["不能仅据前后测断言因果"],
            },
        ),
    ],
)
def test_other_teacher_scenarios_generate_structured_artifacts(
    request_payload, artifact
):
    calls = []

    def handler(http_request):
        body = json.loads(http_request.content)
        calls.append(body)
        return httpx.Response(200, json=_teacher_mock_response(body, artifact))

    request = EDUCATION_REQUEST_ADAPTER.validate_python(request_payload)
    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    result = EducationDataGenerator(
        client, environment_db=_teacher_environment()
    ).generate(request)

    assert result["artifact"] == artifact
    assert result["critics"]["overall_verdict"] == "aligned"
    expected_calls = 5 if request.audience == "class" else 4
    assert len(result["api_calls"]) == expected_calls
    artifact_call = next(
        call
        for call in calls
        if any(
            "Using the tool evidence above" in str(message.get("content") or "")
            for message in call["messages"]
        )
    )
    assert artifact_call["max_tokens"] == 16384


@pytest.mark.parametrize(
    "scenario,extra,expected",
    [
        (
            "student_task_query",
            {
                "task": "解 x²-1=0",
                "student_work": "我只得到 x=1",
                "query_style": "request_check",
            },
            "Student's existing work: 我只得到 x=1",
        ),
        (
            "student_knowledge_query",
            {
                "knowledge_point": "一元二次方程",
                "learning_context": "刚学完配方法",
                "specific_difficulty": "不理解为什么会有两个根",
                "query_style": "request_explanation",
            },
            "Ask a concrete question about the following knowledge point",
        ),
        (
            "student_ppt_query",
            {
                "presentation_title": "配方法",
                "slide_number": 4,
                "slide_content": "x²+6x=(x+3)²-9",
                "specific_difficulty": "不理解为什么要减9",
                "query_style": "request_hint",
            },
            "Visible slide content",
        ),
    ],
)
def test_student_knowledge_and_ppt_query_generation(scenario, extra, expected):
    payloads = []

    def handler(http_request):
        body = json.loads(http_request.content)
        payloads.append(body)
        system = body["messages"][0]["content"]
        if "student-model field selector" in system:
            content = _field_selection_content(
                knowledge=["一元二次方程"], abilities=["A3", "A12"]
            )
        elif "response_format" in body:
            content = _critic_content()
        else:
            content = "老师，这一步为什么要加9再减9？"
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}]
            },
        )

    profile = {
        key: value for key, value in _learner_payload().items() if key != "learner_id"
    }
    request = EDUCATION_REQUEST_ADAPTER.validate_python(
        {"scenario": scenario, **profile, **extra}
    )
    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    result = EducationDataGenerator(client).generate(request)

    assert result["query"].startswith("老师")
    assert len(result["api_calls"]) == 5
    assert expected in payloads[0]["messages"][1]["content"]
    assert expected in payloads[1]["messages"][1]["content"]


def test_student_query_field_selector_may_omit_an_entire_dimension():
    payloads = []

    def handler(http_request):
        body = json.loads(http_request.content)
        payloads.append(body)
        system = body["messages"][0]["content"]
        if "student-model field selector" in system:
            content = _field_selection_content(knowledge=[], abilities=[])
        elif "response_format" in body:
            content = _critic_content()
        else:
            content = "老师，请问我应该从哪里开始？"
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}]
            },
        )

    request = StudentQueryRequest(
        knowledge_scores={"指数函数": 3},
        ability_scores={"A1": 4},
        learning_traits=_learning_traits_payload(),
        task="请老师推荐本周的复习时间安排",
        language="zh",
    )
    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    result = StudentQueryGenerator(client).generate(request)

    assert set(result["critics"]) == {"overall_verdict", "trait"}
    assert result["field_selection"]["discarded_knowledge_points"] == ["指数函数"]
    assert result["field_selection"]["discarded_ability_ids"] == ["A1"]
    assert len(payloads) == 3


@pytest.mark.parametrize(
    "selection,match",
    [
        (
            _field_selection_content(knowledge=["不存在"], abilities=[]),
            "unknown knowledge points",
        ),
        (
            _field_selection_content(knowledge=[], abilities=["A99"]),
            "unknown ability IDs",
        ),
    ],
)
def test_student_query_field_selector_rejects_unknown_fields(selection, match):
    def handler(_http_request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": selection}}
                ]
            },
        )

    request = StudentQueryRequest(
        knowledge_scores={"集合": 2},
        ability_scores={"A7": 2},
        learning_traits=_learning_traits_payload(),
        task="求两个集合的交集",
        language="zh",
    )
    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(ValueError, match=match):
        StudentQueryGenerator(client).generate(request)
    assert len(client.calls) == 1


def test_student_query_field_selector_normalizes_exact_ability_display_label():
    payloads = []

    def handler(http_request):
        body = json.loads(http_request.content)
        payloads.append(body)
        system = body["messages"][0]["content"]
        if "student-model field selector" in system:
            content = _field_selection_content(
                knowledge=["等价关系"],
                abilities=[
                    "A7 分类讨论与完备拆解",
                    "A7 分类讨论与完备拆解",
                ],
            )
        elif "response_format" in body:
            content = _critic_content()
        else:
            content = "老师，我不确定有没有完整检查所有情况。"
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}]
            },
        )

    request = StudentQueryRequest(
        knowledge_scores={"等价关系": 2},
        ability_scores={"A7": 1},
        learning_traits=_learning_traits_payload(),
        task="判断一个关系是否为等价关系",
        language="zh",
    )
    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    result = StudentQueryGenerator(client).generate(request)

    assert result["field_selection"]["abilities"][0]["ability_id"] == "A7"
    assert result["field_selection"]["normalizations"] == [
        {
            "field": "ability_id",
            "from": "A7 分类讨论与完备拆解",
            "to": "A7",
        },
        {
            "field": "ability_id",
            "from": "A7 分类讨论与完备拆解",
            "to": "A7",
        },
    ]
    assert result["field_selection"]["deduplications"][0]["field"] == "ability_id"
    assert result["field_selection"]["deduplications"][0]["value"] == "A7"
    assert [item["id"] for item in result["ability_profile"]] == ["A7"]
    assert result["critics"]["overall_verdict"] == "aligned"


def test_field_selector_input_separates_ability_id_and_name():
    payloads = []

    def handler(http_request):
        body = json.loads(http_request.content)
        payloads.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": _field_selection_content(
                                knowledge=[], abilities=[]
                            )
                        },
                    }
                ]
            },
        )

    request = StudentQueryRequest(
        knowledge_scores={"集合": 2},
        ability_scores={"A7": 2},
        learning_traits=_learning_traits_payload(),
        task="安排复习时间",
    )
    client = DeepSeekClient(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    from tau2.data_construction.modules.profile_selector import (
        select_student_model_fields,
    )

    ability = load_ability_catalog().get("A7")
    select_student_model_fields(
        client,
        task=request.task,
        knowledge_profile=[{"knowledge_point": "集合", "score": 2}],
        ability_profile=[
            {
                "id": "A7",
                "name": ability.name_zh,
                "description": ability.description,
                "score": 2,
            }
        ],
    )
    selector_input = payloads[0]["messages"][1]["content"]
    assert "Ability ID: A7" in selector_input
    assert "Name: 分类讨论与完备拆解" in selector_input
    assert "- A7 分类讨论与完备拆解" not in selector_input


def test_field_selection_schema_accepts_duplicates_for_deterministic_cleanup():
    payload = json.loads(
        _field_selection_content(knowledge=["集合", "集合"], abilities=[])
    )
    selection = StudentModelFieldSelection.model_validate(payload)
    assert [item.knowledge_point for item in selection.knowledge] == ["集合", "集合"]


def test_field_selection_prompt_contains_exact_output_keys():
    assert '"knowledge_point"' in FIELD_SELECTION_SYSTEM_PROMPT
    assert '"ability_id"' in FIELD_SELECTION_SYSTEM_PROMPT
    assert "Use empty arrays" in FIELD_SELECTION_SYSTEM_PROMPT
