"""Rule-based construction of reproducible synthetic student profiles."""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..domains.knowledge import load_knowledge_catalog
from ..domains.traits import (
    REPRESENTATION_ORIENTATIONS,
    SEARCH_STRATEGIES,
    GlobalTraits,
    LearningTraits,
    PrioritizedTraits,
)
from .education_models import LearnerProfile


class ConstructedStudent(BaseModel):
    """Student entry stored in the Mock LMS environment database."""

    model_config = ConfigDict(extra="forbid")
    student_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    level: str = "high_school_grade_10_semester_1"
    goals: list[str] = Field(default_factory=list)
    sessions: list[str] = Field(default_factory=list)
    assignments: list[str] = Field(default_factory=list)
    progress_log: list[str] = Field(default_factory=list)
    student_model: LearnerProfile


def knowledge_points_from_environment(database: dict[str, Any]) -> list[str]:
    """Collect every canonical knowledge point used by imported quiz questions."""
    points = {
        point.strip()
        for quiz in database.get("quiz_records", {}).values()
        for question in quiz.get("questions", [])
        for point in question.get("knowledge_points", [])
        if isinstance(point, str) and point.strip()
    }
    if not points:
        raise ValueError("Environment database contains no question knowledge points")
    load_knowledge_catalog().validate_names(points)
    return sorted(points)


def _random_traits(rng: random.Random) -> LearningTraits:
    representations = sorted(REPRESENTATION_ORIENTATIONS)
    strategies = sorted(SEARCH_STRATEGIES)
    rng.shuffle(representations)
    rng.shuffle(strategies)
    return LearningTraits(
        global_traits=GlobalTraits(
            concept_acquisition=rng.choice(["Relational", "Instrumental"]),
            interaction_expectation=rng.choice(
                ["Guided_Regulated", "Efficiency_Externally_Driven"]
            ),
        ),
        prioritized_traits=PrioritizedTraits(
            representation_priority=representations,
            search_strategy_priority=strategies,
        ),
    )


def construct_students(
    database: dict[str, Any],
    *,
    count: int = 3,
    seed: int = 20261208,
    id_prefix: str = "synthetic_gaoyi1",
) -> list[ConstructedStudent]:
    """Construct students by uniformly sampling every rule-governed profile field."""
    if count < 1:
        raise ValueError("Student count must be positive")
    knowledge_points = knowledge_points_from_environment(database)
    rng = random.Random(seed)
    students = []
    for index in range(1, count + 1):
        student_id = f"{id_prefix}_{index:03d}"
        profile = LearnerProfile(
            learner_id=student_id,
            knowledge_scores={point: rng.randint(1, 3) for point in knowledge_points},
            ability_scores={f"A{number}": rng.randint(1, 5) for number in range(1, 13)},
            learning_traits=_random_traits(rng),
        )
        students.append(
            ConstructedStudent(
                student_id=student_id,
                name=f"模拟学生{index}",
                goals=["完成上海高中数学高一上册学习并形成稳定的概念理解。"],
                student_model=profile,
            )
        )
    return students


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def write_students_to_environment(
    path: Path,
    *,
    count: int = 3,
    seed: int = 20261208,
    id_prefix: str = "synthetic_gaoyi1",
) -> list[ConstructedStudent]:
    """Construct students and write them directly into ``environment_db.json``."""
    path = Path(path)
    database = json.loads(path.read_text(encoding="utf-8"))
    students = construct_students(database, count=count, seed=seed, id_prefix=id_prefix)
    destination = database.setdefault("students", {})
    collisions = [
        student.student_id for student in students if student.student_id in destination
    ]
    if collisions:
        raise FileExistsError(
            "Constructed student IDs already exist: " + ", ".join(collisions)
        )
    destination.update(
        {student.student_id: student.model_dump() for student in students}
    )
    courses = {
        quiz["course_id"]: database.get("slide_outlines", {})
        .get(quiz["course_id"], {})
        .get("course_name", quiz["course_id"])
        for quiz in database.get("quiz_records", {}).values()
        if quiz.get("course_id")
    }
    enrollments = database.setdefault("enrollments", {})
    for student in students:
        for course_id, course_name in sorted(courses.items()):
            enrollment_id = f"enrollment_{student.student_id}_{course_id}"
            if enrollment_id in enrollments:
                raise FileExistsError(
                    f"Constructed enrollment already exists: {enrollment_id}"
                )
            enrollments[enrollment_id] = {
                "enrollment_id": enrollment_id,
                "student_id": student.student_id,
                "course_id": course_id,
                "course_name": course_name,
                "enrolled_at": "2026-09-01",
                "enrollment_state": "active",
                "attendance": [],
                "current_grade": None,
                "grade_breakdown": {},
                "attendance_rate": None,
                "submission_rate": None,
            }
    _atomic_write_json(path, database)
    return students
