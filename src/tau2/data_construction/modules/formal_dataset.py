"""Build the complete formal construction matrix from one Mock LMS fixture."""

from __future__ import annotations

import random
from copy import deepcopy
from typing import Any

from ..domains.tasks import load_education_task_catalog
from .education_models import EDUCATION_REQUEST_ADAPTER, EducationDataRequest

FORMAL_SCENARIOS = load_education_task_catalog().formal_cases()


def _questions(database: dict[str, Any]) -> list[dict[str, Any]]:
    questions = []
    rejected_reasons = {
        "answer_missing",
        "image_asset_missing",
        "choice_options_missing",
    }
    for quiz in database.get("quiz_records", {}).values():
        for question in quiz.get("questions", []):
            if not str(question.get("text") or "").strip():
                continue
            if question.get("assets") or rejected_reasons.intersection(
                question.get("review_reasons") or []
            ):
                continue
            item = deepcopy(question)
            item["course_id"] = quiz.get("course_id")
            item["quiz_id"] = quiz.get("quiz_id")
            item["quiz_title"] = quiz.get("title")
            questions.append(item)
    if not questions:
        raise ValueError("No text-only questions are available in the environment")
    return questions


def _question_prompt(question: dict[str, Any]) -> str:
    choices = question.get("choices") or {}
    rendered_choices = "\n".join(f"{key}. {value}" for key, value in choices.items())
    return "\n".join(
        part for part in (str(question["text"]).strip(), rendered_choices) if part
    )


def _profile(student: dict[str, Any]) -> dict[str, Any]:
    profile = deepcopy(student["student_model"])
    if profile.get("learner_id") != student["student_id"]:
        raise ValueError(
            "Student model learner_id must match its environment student_id"
        )
    return profile


def _student_request_base(student: dict[str, Any]) -> dict[str, Any]:
    profile = _profile(student)
    return {
        "student_id": student["student_id"],
        "knowledge_scores": profile["knowledge_scores"],
        "ability_scores": profile["ability_scores"],
        "learning_traits": profile["learning_traits"],
        "language": "zh",
    }


def _course_id(database: dict[str, Any], student_id: str) -> str:
    course_ids = {
        enrollment["course_id"]
        for enrollment in database.get("enrollments", {}).values()
        if enrollment.get("student_id") == student_id
        and enrollment.get("enrollment_state", "active") == "active"
    }
    if len(course_ids) != 1:
        raise ValueError(
            f"Expected one active course for {student_id}, found {sorted(course_ids)}"
        )
    return next(iter(course_ids))


def build_formal_requests(
    database: dict[str, Any], *, seed: int = 20261208
) -> list[tuple[str, str | None, EducationDataRequest]]:
    """Create one validated request for every student- and teacher-side scenario."""
    students = sorted(
        database.get("students", {}).values(), key=lambda item: item["student_id"]
    )
    if len(students) < 1:
        raise ValueError("The environment database contains no constructed students")
    questions = _questions(database)
    answered = [
        question
        for question in questions
        if str(question.get("reference_answer") or "").strip()
    ]
    if not answered:
        raise ValueError("No answer-keyed text-only question is available")
    rng = random.Random(seed)
    requests = []

    def add(
        case_id: str,
        student: dict[str, Any] | None,
        payload: dict[str, Any],
    ) -> None:
        request = EDUCATION_REQUEST_ADAPTER.validate_python(
            {"scenario": payload.pop("scenario", case_id), **payload}
        )
        requests.append(
            (case_id, student["student_id"] if student is not None else None, request)
        )

    student = rng.choice(students)
    question = rng.choice(answered)
    add(
        "student_task_query",
        student,
        {
            **_student_request_base(student),
            "task": _question_prompt(question),
            "query_style": "request_hint",
        },
    )

    student = rng.choice(students)
    profile = _profile(student)
    knowledge_point = rng.choice(sorted(profile["knowledge_scores"]))
    add(
        "student_knowledge_query",
        student,
        {
            **_student_request_base(student),
            "knowledge_point": knowledge_point,
            "learning_context": "上海高中数学高一上册复习",
            "specific_difficulty": f"理解并独立应用“{knowledge_point}”",
            "query_style": "request_explanation",
        },
    )

    student = rng.choice(students)
    question = rng.choice(answered)
    knowledge_point = question["knowledge_points"][0]
    add(
        "student_ppt_query",
        student,
        {
            **_student_request_base(student),
            "presentation_title": f"高一数学：{knowledge_point}",
            "slide_number": 1,
            "slide_content": (
                f"本页知识点：{knowledge_point}\n"
                f"课堂例题：{_question_prompt(question)}\n"
                "学习要求：识别适用条件，说明推理步骤，并检查结论。"
            ),
            "course_context": "上海高中数学高一上册",
            "specific_difficulty": "看懂例题中条件到第一步推导的联系",
            "query_style": "request_explanation",
        },
    )

    catalog = load_education_task_catalog()
    knowledge_points = sorted(
        {
            point
            for question in answered
            for point in question.get("knowledge_points", [])
        }
    )
    if not knowledge_points:
        raise ValueError("Answer-keyed questions contain no knowledge points")

    for task in catalog.teacher_tasks:
        for audience in task.audiences or []:
            student = rng.choice(students) if audience == "individual" else None
            target = {
                "audience": audience,
                "course_id": _course_id(database, students[0]["student_id"]),
                "student_id": student["student_id"] if student else None,
                "language": "zh",
            }
            case_id = f"{task.scenario}_{audience}"
            if task.scenario == "teacher_assessment":
                selected = rng.sample(knowledge_points, k=min(2, len(knowledge_points)))
                payload = {
                    **target,
                    "assessment_type": "practice",
                    "subject": "上海高中数学高一上册",
                    "scope": "；".join(selected),
                    "item_count": 3,
                    "duration_minutes": 30,
                    "difficulty_target": 3,
                    "zpd_target": "within",
                    "knowledge_points": selected,
                    "ability_targets": ["A1", "A3"],
                    "bloom_levels": ["understand", "apply", "analyze"],
                    "misconception_targets": [
                        "忽略定义的适用条件",
                        "只套公式而不检验结果",
                    ],
                }
            elif task.scenario == "teacher_lesson_plan":
                topic = rng.choice(knowledge_points)
                payload = {
                    **target,
                    "subject": "上海高中数学高一上册",
                    "topic": topic,
                    "duration_minutes": 45,
                    "learning_objectives": [
                        f"解释{topic}的核心概念与适用条件",
                        f"在一道新题中独立应用{topic}",
                    ],
                    "available_resources": ["高一上题库", "板书", "随堂练习"],
                }
            elif task.scenario == "teacher_grading":
                question = rng.choice(answered)
                payload = {
                    **target,
                    "assignment": _question_prompt(question),
                    "student_submission": (
                        f"我判断这题需要用到{question['knowledge_points'][0]}，"
                        "但没有写出进一步推导和最终答案。"
                    ),
                    "reference_answer": str(question["reference_answer"]),
                    "rubric": "概念与方法2分，关键推导5分，结论2分，检验1分。",
                    "max_score": 10,
                    "knowledge_points": question["knowledge_points"],
                    "ability_targets": [],
                }
            elif task.scenario == "teacher_personalized_plan":
                payload = {
                    **target,
                    "subject": "上海高中数学高一上册",
                    "goal": "excellent",
                    "time_horizon_weeks": 8,
                    "weekly_minutes": 240,
                    "constraints": ["每周最多4小时"],
                    "available_resources": ["高一上题库", "课堂讲义", "错题记录"],
                }
            elif task.scenario == "teacher_risk_assessment":
                payload = {
                    **target,
                    "subject": "上海高中数学高一上册",
                    "observed_evidence": [],
                    "assessment_history": [
                        "当前只有规则构造的学生模型，尚无纵向测验记录。"
                    ],
                }
            elif task.scenario == "teacher_learning_gain":
                payload = {
                    **target,
                    "subject": "上海高中数学高一上册",
                    "observed_evidence": [],
                }
            else:
                raise AssertionError(f"Unsupported teacher scenario: {task.scenario}")
            add(
                case_id,
                student,
                {"scenario": task.scenario, **payload},
            )

    if tuple(scenario for scenario, _, _ in requests) != FORMAL_SCENARIOS:
        raise AssertionError("Formal construction matrix is incomplete")
    return requests
