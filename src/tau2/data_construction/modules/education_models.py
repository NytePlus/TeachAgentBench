"""Contracts for the complete teacher- and student-side construction matrix."""

from math import isclose
from typing import Annotated, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)

from tau2.domains.canvas_tutoring.data_model import AssignmentGradingItem

from ..domains.traits import LearningTraits

Language = Literal["zh", "en"]
BloomLevel = Literal["remember", "understand", "apply", "analyze", "evaluate", "create"]
QueryStyle = Literal[
    "direct",
    "show_work",
    "request_hint",
    "request_explanation",
    "request_check",
]


class ScoredState(BaseModel):
    """Strict ZPD knowledge levels and five-level mathematical abilities."""

    model_config = ConfigDict(extra="forbid")
    knowledge_scores: dict[str, int] = Field(min_length=1)
    ability_scores: dict[str, int] = Field(min_length=1)

    @field_validator("knowledge_scores", "ability_scores", mode="before")
    @classmethod
    def validate_score_types(cls, value):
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
    def validate_knowledge_scores(cls, value: dict[str, int]) -> dict[str, int]:
        for key, score in value.items():
            if not 1 <= score <= 3:
                raise ValueError(f"Knowledge score must be from 1 to 3: {key}")
        return value

    @field_validator("ability_scores")
    @classmethod
    def validate_ability_scores(cls, value: dict[str, int]) -> dict[str, int]:
        for key, score in value.items():
            if not 1 <= score <= 5:
                raise ValueError(f"Ability score must be from 1 to 5: {key}")
        return value


class LearnerProfile(ScoredState):
    """One synthetic learner state stored in the benchmark environment."""

    learner_id: str = Field(min_length=1)
    learning_traits: LearningTraits | None = None


class TeacherRequestBase(BaseModel):
    """Shared teacher-side audience and language contract."""

    model_config = ConfigDict(extra="forbid")
    audience: Literal["individual", "class"]
    learners: list[LearnerProfile] = Field(min_length=1)
    language: Language = "zh"

    @model_validator(mode="after")
    def validate_audience(self):
        if self.audience == "individual" and len(self.learners) != 1:
            raise ValueError("Individual audience requires exactly one learner")
        return self


class TeacherAssessmentRequest(TeacherRequestBase):
    """Generate an answer-keyed exam or practice set."""

    scenario: Literal["teacher_assessment"]
    assessment_type: Literal["exam", "practice"]
    subject: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    item_count: int = Field(ge=1, le=50)
    duration_minutes: int = Field(ge=1, le=600)
    difficulty_target: int = Field(ge=1, le=5)
    zpd_target: Literal["below", "within", "above"] = "within"
    knowledge_points: list[str] = Field(min_length=1)
    ability_targets: list[str] = Field(min_length=1)
    bloom_levels: list[BloomLevel] = Field(min_length=2)
    misconception_targets: list[str] = Field(default_factory=list)

    @field_validator("bloom_levels")
    @classmethod
    def validate_distinct_bloom_levels(cls, value: list[BloomLevel]):
        if len(set(value)) < 2:
            raise ValueError("Assessment must cover at least two Bloom levels")
        return value


class TeacherLessonPlanRequest(TeacherRequestBase):
    """Generate a conceptually complete and interactive lesson plan."""

    scenario: Literal["teacher_lesson_plan"]
    subject: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    duration_minutes: int = Field(ge=1, le=600)
    learning_objectives: list[str] = Field(min_length=1)
    prerequisite_gaps: list[str] = Field(default_factory=list)
    review_targets: list[str] = Field(default_factory=list)
    available_resources: list[str] = Field(default_factory=list)


class HomeworkGradingItem(AssignmentGradingItem):
    """Submission item with the construction-only reference answer."""

    reference_answer: str = Field(min_length=1)


class TeacherGradingRequest(BaseModel):
    """Grade one submission against an explicit task and answer basis."""

    model_config = ConfigDict(extra="forbid")
    scenario: Literal["teacher_grading"]
    learner: LearnerProfile | None = None
    course_id: str | None = Field(default=None, min_length=1)
    student_id: str | None = Field(default=None, min_length=1)
    assignment_id: str | None = Field(default=None, min_length=1)
    assignment_number: int | None = Field(default=None, ge=1, strict=True)
    assignment_items: list[HomeworkGradingItem] | None = Field(
        default=None, min_length=2
    )
    assignment: str | None = Field(default=None, min_length=1)
    student_submission: str | None = Field(default=None, min_length=1)
    reference_answer: str | None = Field(default=None, min_length=1)
    rubric: str | None = Field(default=None, min_length=1)
    max_score: float = Field(gt=0)
    knowledge_points: list[str] = Field(min_length=1)
    ability_targets: list[str] = Field(default_factory=list)
    language: Language = "zh"

    @property
    def assignment_title(self) -> str | None:
        """Return the title that identifies the assignment in the LMS."""
        if self.assignment_number is None:
            return None
        return (
            f"第{self.assignment_number}次作业"
            if self.language == "zh"
            else f"Assignment {self.assignment_number}"
        )

    @model_validator(mode="after")
    def validate_grading_unit(self):
        """Validate either a numbered assignment or a historical single item."""
        single = (
            self.assignment,
            self.student_submission,
            self.reference_answer,
            self.rubric,
        )
        if self.assignment_items is None:
            if (
                self.learner is None
                or self.assignment_id is not None
                or self.assignment_number is not None
                or any(value is None for value in single)
            ):
                raise ValueError(
                    "Provide a numbered assignment or all historical grading fields"
                )
            return self
        if (
            self.assignment_number is None
            or self.course_id is None
            or self.student_id is None
        ):
            raise ValueError("An assignment requires a number and a single student")
        if any(value is not None for value in single):
            raise ValueError(
                "Use assignment_items exclusively for a numbered assignment"
            )
        if [item.item_number for item in self.assignment_items] != list(
            range(1, len(self.assignment_items) + 1)
        ):
            raise ValueError("Assignment item numbers must be consecutive from 1")
        if not isclose(
            sum(item.points_possible for item in self.assignment_items), self.max_score
        ):
            raise ValueError("Assignment total must equal its item points")
        return self


class TeacherPersonalizedPlanRequest(TeacherRequestBase):
    """Generate a plan toward passing, excellence, or mastery."""

    scenario: Literal["teacher_personalized_plan"]
    subject: str = Field(min_length=1)
    goal: Literal["pass", "excellent", "mastery"]
    time_horizon_weeks: int = Field(ge=1, le=104)
    weekly_minutes: int = Field(ge=1)
    constraints: list[str] = Field(default_factory=list)
    available_resources: list[str] = Field(default_factory=list)


class TeacherRiskRequest(TeacherRequestBase):
    """Identify learning risks without inventing unsupported diagnoses."""

    scenario: Literal["teacher_risk_assessment"]
    subject: str = Field(min_length=1)
    observed_evidence: list[str] = Field(min_length=1)
    assessment_history: list[str] = Field(default_factory=list)


class TeacherLearningGainRequest(BaseModel):
    """Compare before/after states and evidence for one learner."""

    model_config = ConfigDict(extra="forbid")
    scenario: Literal["teacher_learning_gain"]
    subject: str = Field(min_length=1)
    before: LearnerProfile
    after: LearnerProfile
    observed_evidence: list[str] = Field(min_length=1)
    language: Language = "zh"

    @model_validator(mode="after")
    def validate_same_learner(self):
        if self.before.learner_id != self.after.learner_id:
            raise ValueError("Before and after states must refer to the same learner")
        return self


class StudentRequestBase(ScoredState):
    """Shared state for student-authored opening queries."""

    student_id: str | None = Field(default=None, min_length=1)
    learning_traits: LearningTraits
    language: Language = "zh"


class StudentTaskQueryRequest(StudentRequestBase):
    """Ask for help with one concrete task."""

    scenario: Literal["student_task_query"]
    task: str = Field(min_length=1)
    student_work: str | None = None
    query_style: QueryStyle | None = None


class StudentKnowledgeQueryRequest(StudentRequestBase):
    """Ask about a knowledge point rather than a supplied exercise."""

    scenario: Literal["student_knowledge_query"]
    knowledge_point: str = Field(min_length=1)
    learning_context: str | None = None
    specific_difficulty: str | None = None
    query_style: QueryStyle | None = None

    @model_validator(mode="after")
    def validate_target_state(self):
        if self.knowledge_point not in self.knowledge_scores:
            raise ValueError("knowledge_scores must include knowledge_point")
        return self


class StudentPPTQueryRequest(StudentRequestBase):
    """Ask a question grounded in visible presentation content."""

    scenario: Literal["student_ppt_query"]
    presentation_title: str = Field(min_length=1)
    slide_number: int | None = Field(default=None, ge=1)
    slide_content: str = Field(min_length=1)
    course_context: str | None = None
    specific_difficulty: str | None = None
    query_style: QueryStyle | None = None


EducationDataRequest = Annotated[
    Union[
        TeacherAssessmentRequest,
        TeacherLessonPlanRequest,
        TeacherGradingRequest,
        TeacherPersonalizedPlanRequest,
        TeacherRiskRequest,
        TeacherLearningGainRequest,
        StudentTaskQueryRequest,
        StudentKnowledgeQueryRequest,
        StudentPPTQueryRequest,
    ],
    Field(discriminator="scenario"),
]
EDUCATION_REQUEST_ADAPTER = TypeAdapter(EducationDataRequest)
