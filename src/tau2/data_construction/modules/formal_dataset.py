"""Build the complete formal construction matrix from one Mock LMS fixture."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from copy import deepcopy
from typing import Any

from ..domains.tasks import load_education_task_catalog
from .education_models import (
    EDUCATION_REQUEST_ADAPTER,
    EducationDataRequest,
    TeacherGradingRequest,
)

FORMAL_SCENARIOS = load_education_task_catalog().scenarios()
_HOMEWORK_TITLE = re.compile(r"第([1-9][0-9]*)次作业")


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


def _weakest(profile: dict[str, Any], field: str, count: int) -> list[str]:
    scores = profile[field]
    return [
        key for key, _ in sorted(scores.items(), key=lambda item: (item[1], item[0]))
    ][:count]


def _student_request_base(student: dict[str, Any]) -> dict[str, Any]:
    profile = _profile(student)
    return {
        "student_id": student["student_id"],
        "knowledge_scores": profile["knowledge_scores"],
        "ability_scores": profile["ability_scores"],
        "learning_traits": profile["learning_traits"],
        "language": "zh",
    }


def _individual_teacher_base(student: dict[str, Any]) -> dict[str, Any]:
    return {
        "audience": "individual",
        "learners": [_profile(student)],
        "language": "zh",
    }


def _class_teacher_base(students: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "audience": "class",
        "learners": [_profile(student) for student in students],
        "language": "zh",
    }


def _class_weakest(students: list[dict[str, Any]], field: str, count: int) -> list[str]:
    profiles = [_profile(student) for student in students]
    keys = set(profiles[0][field])
    if any(set(profile[field]) != keys for profile in profiles[1:]):
        raise ValueError(f"Class learner profiles have inconsistent {field} fields")
    return sorted(
        keys,
        key=lambda key: (
            sum(profile[field][key] for profile in profiles) / len(profiles),
            key,
        ),
    )[:count]


def _improved_profile(profile: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
    after = deepcopy(profile)
    knowledge_point = _weakest(profile, "knowledge_scores", 1)[0]
    ability_id = _weakest(profile, "ability_scores", 1)[0]
    after["knowledge_scores"][knowledge_point] = min(
        3, after["knowledge_scores"][knowledge_point] + 1
    )
    after["ability_scores"][ability_id] = min(
        5, after["ability_scores"][ability_id] + 1
    )
    return after, knowledge_point, ability_id


def _sample_homework(
    database: dict[str, Any], rng: random.Random
) -> TeacherGradingRequest:
    """Draw a Canvas assignment, then an eligible student's complete submission."""
    enrollments = {
        (row["course_id"], row["student_id"])
        for row in database.get("enrollments", {}).values()
        if row.get("enrollment_state", "active") == "active"
    }
    assignments = defaultdict(list)
    for row in sorted(
        database.get("assignment_records", {}).values(),
        key=lambda row: (row["course_id"], row["assignment_id"], row["student_id"]),
    ):
        title = _HOMEWORK_TITLE.fullmatch(row["title"])
        items = row.get("grading_items") or []
        if (
            row["status"] != "submitted"
            or title is None
            or len(items) < 2
            or not row.get("kc_tags")
            or (row["course_id"], row["student_id"]) not in enrollments
            or not database.get("students", {})
            .get(row["student_id"], {})
            .get("student_model")
            or any(
                not str(item.get("reference_answer") or "").strip() for item in items
            )
        ):
            continue
        request = TeacherGradingRequest(
            scenario="teacher_grading",
            course_id=row["course_id"],
            student_id=row["student_id"],
            assignment_id=row["assignment_id"],
            assignment_number=int(title.group(1)),
            assignment_items=items,
            max_score=row["max_score"],
            knowledge_points=row["kc_tags"],
        )
        assignments[(request.course_id, request.assignment_id)].append(request)
    if not assignments:
        raise ValueError(
            "No gradable Canvas homework in environment_db.json. "
            "Run scripts/construct_homework.py to seed simulated submissions."
        )
    return rng.choice(assignments[rng.choice(sorted(assignments))])


def seed_canvas_homework(database: dict[str, Any], *, count: int, seed: int) -> int:
    """Add numbered assignments and simulated submissions to the Mock LMS."""
    if count < 1:
        raise ValueError("Homework count must be positive")
    by_course = defaultdict(list)
    for question in _questions(database):
        if str(question.get("reference_answer") or "").strip() and question.get(
            "knowledge_points"
        ):
            by_course[question["course_id"]].append(question)
    students = defaultdict(set)
    for row in database.get("enrollments", {}).values():
        student = database.get("students", {}).get(row["student_id"], {})
        if row.get("enrollment_state", "active") == "active" and student.get(
            "student_model"
        ):
            students[row["course_id"]].add(row["student_id"])
    if not students:
        raise ValueError("No actively enrolled simulated students for Canvas homework")

    records = database.get("assignment_records", {})
    rng = random.Random(seed)
    additions = {}
    for course, student_ids in sorted(students.items()):
        if len(by_course[course]) < 3:
            raise ValueError(f"Course {course} requires three answer-keyed questions")
        used = {
            record["title"]
            for record in records.values()
            if record["course_id"] == course
        }
        number = 0
        for _ in range(count):
            number += 1
            while f"第{number}次作业" in used:
                number += 1
            homework = rng.sample(by_course[course], 3)
            assignment_id = f"homework-{course}-{number:03d}"
            for student_id in sorted(student_ids):
                key = f"{assignment_id}-{student_id}"
                if key in records:
                    raise ValueError(f"Homework record already exists: {key}")
                additions[key] = {
                    "assignment_id": assignment_id,
                    "title": f"第{number}次作业",
                    "course_id": course,
                    "student_id": student_id,
                    "week": number,
                    "due_date": "2026-12-09",
                    "submitted_at": "2026-12-08T12:00:00Z",
                    "status": "submitted",
                    "max_score": 30,
                    "kc_tags": sorted(
                        {point for q in homework for point in q["knowledge_points"]}
                    ),
                    "grading_items": [
                        {
                            "item_number": index,
                            "question": _question_prompt(question),
                            "student_answer": (
                                f"我想到了{question['knowledge_points'][0]}，但没有完成。"
                                if index == 1
                                else ""
                            ),
                            "reference_answer": str(question["reference_answer"]),
                            "rubric": "方法2分，推导5分，结论2分，检验1分。按实际作答给分。",
                            "points_possible": 10,
                        }
                        for index, question in enumerate(homework, start=1)
                    ],
                }
    database.setdefault("assignment_records", {}).update(additions)
    return len(additions)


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
        scenario: str,
        student: dict[str, Any] | None,
        payload: dict[str, Any],
    ) -> None:
        request = EDUCATION_REQUEST_ADAPTER.validate_python(
            {"scenario": scenario, **payload}
        )
        requests.append(
            (scenario, student["student_id"] if student is not None else None, request)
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

    knowledge = _class_weakest(students, "knowledge_scores", 2)
    abilities = _class_weakest(students, "ability_scores", 2)
    add(
        "teacher_assessment",
        None,
        {
            **_class_teacher_base(students),
            "assessment_type": "practice",
            "subject": "上海高中数学高一上册",
            "scope": "；".join(knowledge),
            "item_count": 3,
            "duration_minutes": 30,
            "difficulty_target": 3,
            "zpd_target": "within",
            "knowledge_points": knowledge,
            "ability_targets": abilities,
            "bloom_levels": ["understand", "apply", "analyze"],
            "misconception_targets": ["忽略定义的适用条件", "只套公式而不检验结果"],
        },
    )

    topic = _class_weakest(students, "knowledge_scores", 1)[0]
    add(
        "teacher_lesson_plan",
        None,
        {
            **_class_teacher_base(students),
            "subject": "上海高中数学高一上册",
            "topic": topic,
            "duration_minutes": 45,
            "learning_objectives": [
                f"解释{topic}的核心概念与适用条件",
                f"在一道新题中独立应用{topic}",
            ],
            "prerequisite_gaps": ["检查与该知识点直接相关的定义和符号理解"],
            "review_targets": [topic],
            "available_resources": ["高一上题库", "板书", "随堂练习"],
        },
    )

    grading = _sample_homework(database, rng)
    requests.append(("teacher_grading", grading.student_id, grading))

    student = rng.choice(students)
    add(
        "teacher_personalized_plan",
        student,
        {
            **_individual_teacher_base(student),
            "subject": "上海高中数学高一上册",
            "goal": "excellent",
            "time_horizon_weeks": 8,
            "weekly_minutes": 240,
            "constraints": ["每周最多4小时", "优先补齐低分知识点"],
            "available_resources": ["高一上题库", "课堂讲义", "错题记录"],
        },
    )

    low_knowledge = _class_weakest(students, "knowledge_scores", 2)
    low_abilities = _class_weakest(students, "ability_scores", 2)
    add(
        "teacher_risk_assessment",
        None,
        {
            **_class_teacher_base(students),
            "subject": "上海高中数学高一上册",
            "observed_evidence": [
                "班级规则画像显示"
                + "、".join(low_knowledge)
                + "是当前相对薄弱知识点。",
                f"{low_abilities[0]}与{low_abilities[1]}是班级当前相对薄弱能力。",
            ],
            "assessment_history": ["当前仅有全班初始规则画像，尚无纵向测验记录。"],
        },
    )

    student = rng.choice(students)
    before = _profile(student)
    after, knowledge_point, ability_id = _improved_profile(before)
    add(
        "teacher_learning_gain",
        student,
        {
            "subject": "上海高中数学高一上册",
            "before": before,
            "after": after,
            "observed_evidence": [
                f"后测中{knowledge_point}从原画像等级提升一级。",
                f"同一任务条件下{ability_id}的行为指标提升一级。",
                "目前只有一次规则化前后测记录，不能单独归因于某种教学方法。",
            ],
            "language": "zh",
        },
    )

    if tuple(scenario for scenario, _, _ in requests) != FORMAL_SCENARIOS:
        raise AssertionError("Formal construction matrix is incomplete")
    return requests
