"""Read-only tools for teacher-side construction to inspect synthetic learners."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from ..domains.abilities import load_ability_catalog
from ..domains.traits import LearningTraits, render_learning_traits
from ..measurement.ordinal import five_level_label
from ..measurement.zpd import ZPD_KNOWLEDGE_LEVELS

STUDENT_MODEL_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_students",
            "description": (
                "List the students enrolled in a course. Use this for class-facing "
                "teacher tasks before inspecting relevant student models."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "course_id": {
                        "type": "string",
                        "description": "Course identifier from the teacher request.",
                    }
                },
                "required": ["course_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_student_model",
            "description": (
                "Read one synthetic student's knowledge, mathematical abilities, "
                "and learning-and-thinking traits. Ratings are returned as model-facing "
                "interpretations rather than numeric scores."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "student_id": {
                        "type": "string",
                        "description": "Student identifier to inspect.",
                    }
                },
                "required": ["student_id"],
                "additionalProperties": False,
            },
        },
    },
]


class StudentModelTools:
    """Resolve target students from a Mock LMS database without prompt injection."""

    def __init__(self, database: dict[str, Any], *, language: str = "zh"):
        self.database = database
        self.language = language
        self.abilities = load_ability_catalog()

    def list_students(self, course_id: str) -> list[dict[str, str]]:
        """Return stable identifiers for all active students in one course."""
        student_ids = sorted(
            {
                enrollment["student_id"]
                for enrollment in self.database.get("enrollments", {}).values()
                if enrollment.get("course_id") == course_id
                and enrollment.get("enrollment_state", "active") == "active"
            }
        )
        return [
            {
                "student_id": student_id,
                "name": str(
                    self.database.get("students", {})
                    .get(student_id, {})
                    .get("name", student_id)
                ),
            }
            for student_id in student_ids
        ]

    def get_student_model(self, student_id: str) -> dict[str, Any]:
        """Return a score-free, fully explained model for one synthetic student."""
        try:
            student = self.database["students"][student_id]
        except KeyError as exc:
            raise ValueError(f"Unknown student_id: {student_id}") from exc
        model = deepcopy(student.get("student_model") or {})
        knowledge_scores = model.get("knowledge_scores") or {}
        ability_scores = model.get("ability_scores") or {}
        traits = LearningTraits.model_validate(model.get("learning_traits"))
        return {
            "student_id": student_id,
            "name": student.get("name", student_id),
            "knowledge": [
                {
                    "knowledge_point": name,
                    "interpretation": ZPD_KNOWLEDGE_LEVELS[score][self.language],
                }
                for name, score in knowledge_scores.items()
            ],
            "abilities": [
                {
                    "ability_id": ability_id,
                    "name": (
                        self.abilities.get(ability_id).name_zh
                        if self.language == "zh"
                        else self.abilities.get(ability_id).name_en
                    ),
                    "level": five_level_label(score),
                    "description": self.abilities.get(ability_id).description,
                }
                for ability_id, score in ability_scores.items()
            ],
            "learning_and_thinking_traits": render_learning_traits(
                traits, self.language
            ),
        }

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        """Dispatch only the two read-only construction tools."""
        if name == "list_students":
            return self.list_students(**arguments)
        if name == "get_student_model":
            return self.get_student_model(**arguments)
        raise ValueError(f"Unknown student-model tool: {name}")
