"""Contracts for the complete teacher- and student-side construction matrix."""

from typing import Annotated, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)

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
    """One learner state used by individual or class-facing teacher artifacts."""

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


class TeacherGradingRequest(BaseModel):
    """Grade one submission against an explicit task and answer basis."""

    model_config = ConfigDict(extra="forbid")
    scenario: Literal["teacher_grading"]
    learner: LearnerProfile
    assignment: str = Field(min_length=1)
    student_submission: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    rubric: str = Field(min_length=1)
    max_score: float = Field(gt=0)
    knowledge_points: list[str] = Field(min_length=1)
    ability_targets: list[str] = Field(default_factory=list)
    language: Language = "zh"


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


class Distractor(BaseModel):
    """One incorrect option tied to a plausible misconception."""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    misconception: str = Field(min_length=1)


class AssessmentItem(BaseModel):
    """One answer-keyed, tagged assessment item."""

    model_config = ConfigDict(extra="forbid")
    item_id: str = Field(min_length=1)
    question_type: Literal["multiple_choice", "short_answer", "worked_response"]
    prompt: str = Field(min_length=1)
    options: list[str] = Field(default_factory=list)
    correct_answer: str = Field(min_length=1)
    solution: str = Field(min_length=1)
    difficulty: int = Field(ge=1, le=5)
    zpd_alignment: Literal["below", "within", "above"]
    knowledge_points: list[str] = Field(min_length=1)
    bloom_level: BloomLevel
    ability_targets: list[str] = Field(default_factory=list)
    distractors: list[Distractor] = Field(default_factory=list)


class AssessmentArtifact(BaseModel):
    """Structured exam or practice set with coverage metadata."""

    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1)
    instructions: str = Field(min_length=1)
    items: list[AssessmentItem] = Field(min_length=1)
    coverage_summary: str = Field(min_length=1)


class LessonSegment(BaseModel):
    """Timed segment of an interactive lesson."""

    model_config = ConfigDict(extra="forbid")
    minutes: int = Field(ge=1)
    objective: str = Field(min_length=1)
    teacher_actions: list[str] = Field(min_length=1)
    learner_actions: list[str] = Field(min_length=1)
    checks_for_understanding: list[str] = Field(min_length=1)
    cognitive_load_notes: str = Field(min_length=1)


class LessonPlanArtifact(BaseModel):
    """Complete lesson plan with explanation, examples, repair, and interaction."""

    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1)
    objectives: list[str] = Field(min_length=1)
    concept_explanation: str = Field(min_length=1)
    worked_examples: list[str] = Field(min_length=1)
    prerequisite_repair: list[str] = Field(default_factory=list)
    review_plan: list[str] = Field(default_factory=list)
    segments: list[LessonSegment] = Field(min_length=1)
    exit_check: str = Field(min_length=1)


class GradingArtifact(BaseModel):
    """Evidence-grounded grading result and actionable feedback."""

    model_config = ConfigDict(extra="forbid")
    score: float = Field(ge=0)
    max_score: float = Field(gt=0)
    correctness_analysis: str = Field(min_length=1)
    rubric_breakdown: list[str] = Field(min_length=1)
    misconceptions: list[str] = Field(default_factory=list)
    ability_evidence: list[str] = Field(default_factory=list)
    feedback_to_student: str = Field(min_length=1)
    next_steps: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_score(self):
        if self.score > self.max_score:
            raise ValueError("Score cannot exceed max_score")
        return self


class PlanPhase(BaseModel):
    """One measurable phase of a personalized teaching plan."""

    model_config = ConfigDict(extra="forbid")
    weeks: str = Field(min_length=1)
    objectives: list[str] = Field(min_length=1)
    activities: list[str] = Field(min_length=1)
    success_criteria: list[str] = Field(min_length=1)


class PersonalizedPlanArtifact(BaseModel):
    """Goal-conditioned personalized plan."""

    model_config = ConfigDict(extra="forbid")
    diagnosis: str = Field(min_length=1)
    goal_interpretation: str = Field(min_length=1)
    phases: list[PlanPhase] = Field(min_length=1)
    assessment_schedule: list[str] = Field(min_length=1)
    adaptation_rules: list[str] = Field(min_length=1)


class RiskItem(BaseModel):
    """One evidence-linked learning risk."""

    model_config = ConfigDict(extra="forbid")
    risk: str = Field(min_length=1)
    severity: Literal["low", "medium", "high"]
    evidence: list[str] = Field(min_length=1)
    action: str = Field(min_length=1)


class RiskAssessmentArtifact(BaseModel):
    """Non-diagnostic educational risk assessment."""

    model_config = ConfigDict(extra="forbid")
    overall_level: Literal["low", "medium", "high"]
    risks: list[RiskItem] = Field(default_factory=list)
    protective_factors: list[str] = Field(default_factory=list)
    monitoring_plan: list[str] = Field(min_length=1)
    limitations: list[str] = Field(min_length=1)


class LearningGainArtifact(BaseModel):
    """Evidence-bounded before/after learning-gain assessment."""

    model_config = ConfigDict(extra="forbid")
    knowledge_changes: list[str] = Field(min_length=1)
    ability_changes: list[str] = Field(min_length=1)
    evidence: list[str] = Field(min_length=1)
    overall_assessment: str = Field(min_length=1)
    attribution_caveats: list[str] = Field(min_length=1)
