"""Strict input and output contracts for synthetic written student work."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator


class SolveRequest(BaseModel):
    """Choose exactly one target; mastery and ability possession are independent."""

    model_config = ConfigDict(extra="forbid")
    knowledge_point: str | None = Field(default=None, min_length=1)
    question_id: str | None = Field(default=None, min_length=1)
    quiz_id: str | None = None
    course_id: str | None = None
    knowledge_known: StrictBool
    abilities: dict[str, StrictBool] = Field(min_length=1)
    language: Literal["zh", "en"] = "zh"

    @model_validator(mode="after")
    def validate_target(self):
        """Reject ambiguous targets and whitespace-only identifiers."""
        if bool(self.knowledge_point) == bool(self.question_id):
            raise ValueError("Provide exactly one of knowledge_point or question_id")
        for field in ["knowledge_point", "question_id"]:
            value = getattr(self, field)
            if value is not None and not value.strip():
                raise ValueError(f"{field} cannot be blank")
        return self


class Question(BaseModel):
    """Student-visible problem plus provenance, deliberately without answer keys."""

    model_config = ConfigDict(extra="forbid")
    question_id: str
    text: str = Field(min_length=1)
    choices: dict[str, str] = Field(default_factory=dict)
    knowledge_point: str | None = None
    source: dict = Field(default_factory=dict)

    def student_view(self) -> dict:
        """Only statement and choices enter the student's question payload."""
        return {"text": self.text, "choices": self.choices}


class StudentAnswer(BaseModel):
    """Visible written work and final answer, not a diagnostic explanation."""

    model_config = ConfigDict(extra="forbid")
    work: str = Field(min_length=1)
    final_answer: str = Field(min_length=1)
