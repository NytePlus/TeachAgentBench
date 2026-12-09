"""Validated scenario catalog for student- and teacher-side construction tasks."""

from importlib.resources import files
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EducationTask(BaseModel):
    """One configured construction scenario."""

    model_config = ConfigDict(extra="forbid")
    scenario: str = Field(pattern=r"^(student|teacher)_[a-z_]+$")
    name_zh: str = Field(min_length=1)
    name_en: str = Field(min_length=1)
    description: str = Field(min_length=1)
    audiences: list[Literal["individual", "class"]] | None = None

    @model_validator(mode="after")
    def validate_audiences(self):
        """Require an explicit, duplicate-free audience dimension for teachers."""
        if self.scenario.startswith("student_") and self.audiences is not None:
            raise ValueError("Student tasks must not declare teacher audiences")
        if self.scenario.startswith("teacher_"):
            if not self.audiences:
                raise ValueError("Teacher tasks must declare at least one audience")
            if len(self.audiences) != len(set(self.audiences)):
                raise ValueError("Teacher task audiences must be unique")
        return self


class EducationTaskCatalog(BaseModel):
    """Ordered student and teacher task definitions."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str
    student_tasks: list[EducationTask] = Field(min_length=1)
    teacher_tasks: list[EducationTask] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_catalog(self):
        """Reject duplicate or incorrectly grouped scenarios."""
        if self.schema_version != "1.1":
            raise ValueError("Education task catalog must use schema 1.1")
        student_ids = [item.scenario for item in self.student_tasks]
        teacher_ids = [item.scenario for item in self.teacher_tasks]
        if any(not item.startswith("student_") for item in student_ids):
            raise ValueError("student_tasks may only contain student scenarios")
        if any(not item.startswith("teacher_") for item in teacher_ids):
            raise ValueError("teacher_tasks may only contain teacher scenarios")
        all_ids = [*student_ids, *teacher_ids]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Education task scenarios must be unique")
        return self

    def scenarios(
        self, kind: Literal["student", "teacher"] | None = None
    ) -> tuple[str, ...]:
        """Return configured scenario IDs in their declared order."""
        if kind == "student":
            tasks = self.student_tasks
        elif kind == "teacher":
            tasks = self.teacher_tasks
        else:
            tasks = [*self.student_tasks, *self.teacher_tasks]
        return tuple(item.scenario for item in tasks)

    def formal_cases(self) -> tuple[str, ...]:
        """Return student scenarios plus configured teacher audience cases."""
        student_cases = [item.scenario for item in self.student_tasks]
        teacher_cases = [
            f"{item.scenario}_{audience}"
            for item in self.teacher_tasks
            for audience in item.audiences or []
        ]
        return tuple([*student_cases, *teacher_cases])


def load_education_task_catalog(
    path: str | Path | None = None,
) -> EducationTaskCatalog:
    """Load the bundled task catalog or an explicit replacement."""
    text = (
        Path(path).read_text(encoding="utf-8")
        if path
        else files("tau2.data_construction.domains")
        .joinpath("config/education_tasks.json")
        .read_text(encoding="utf-8")
    )
    return EducationTaskCatalog.model_validate_json(text)
