"""Strict contracts for synthetic student answers and task queries."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from ..domains.traits import LearningTraits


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


class StudentQueryRequest(BaseModel):
    """Profile and task used to synthesize one student's concrete query."""

    model_config = ConfigDict(extra="forbid")
    knowledge_scores: dict[str, int] = Field(min_length=1)
    ability_scores: dict[str, int] = Field(min_length=1)
    learning_traits: LearningTraits
    task: str = Field(min_length=1)
    language: Literal["zh", "en"] = "zh"

    @field_validator("knowledge_scores", "ability_scores", mode="before")
    @classmethod
    def validate_score_types(cls, value):
        """Reject booleans and strings instead of coercing them to scores."""
        if not isinstance(value, dict):
            return value
        for key, score in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Score keys must be nonempty strings")
            if type(score) is not int:
                raise ValueError(f"Score must be a JSON integer: {key}")
        return value

    @field_validator("knowledge_scores")
    @classmethod
    def validate_knowledge_score_ranges(cls, value: dict[str, int]) -> dict[str, int]:
        """Require the three theoretical ZPD ranges."""
        for key, score in value.items():
            if not 1 <= score <= 3:
                raise ValueError(f"Knowledge score must be from 1 to 3: {key}")
        return value

    @field_validator("ability_scores")
    @classmethod
    def validate_ability_score_ranges(cls, value: dict[str, int]) -> dict[str, int]:
        """Retain the five-point ability scale."""
        for key, score in value.items():
            if not 1 <= score <= 5:
                raise ValueError(f"Ability score must be from 1 to 5: {key}")
        return value

    @field_validator("task")
    @classmethod
    def validate_nonblank_text(cls, value: str) -> str:
        """Reject whitespace-only profile and task descriptions."""
        if not value.strip():
            raise ValueError("Text fields cannot be blank")
        return value
