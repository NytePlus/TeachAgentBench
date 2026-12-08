from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from tau2.domains.edu_agent.dataset import dataset_root
from tau2.environment.db import DB


class Student(BaseModel):
    student_id: str = Field(description="Unique student identifier.")
    name: str = Field(description="Student full name.")
    level: str = Field(description="Student level, e.g., middle_school, high_school.")
    goals: List[str] = Field(default_factory=list, description="Learning goals.")
    sessions: List[str] = Field(
        default_factory=list, description="Session IDs linked to this student."
    )
    assignments: List[str] = Field(
        default_factory=list, description="Assignment IDs linked to this student."
    )
    progress_log: List[str] = Field(
        default_factory=list, description="Free-form progress notes."
    )
    student_model: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Synthetic knowledge, mathematical-ability, and learning-trait state."
        ),
    )


SessionStatus = Literal["scheduled", "completed", "cancelled"]
Modality = Literal["online", "in_person"]


class Session(BaseModel):
    session_id: str = Field(description="Unique session identifier.")
    student_id: str = Field(description="Student identifier.")
    tutor_name: str = Field(description="Tutor or instructor name.")
    subject: str = Field(description="Subject focus for the session.")
    start_time: str = Field(
        description="Planned start time in ISO format, e.g., 2024-09-01T15:00:00."
    )
    duration_minutes: int = Field(description="Session duration in minutes.")
    modality: Modality = Field(description="Session modality.")
    status: SessionStatus = Field(
        description="Current session status.", default="scheduled"
    )
    notes: List[str] = Field(default_factory=list, description="Session notes.")


AssignmentStatus = Literal["assigned", "submitted", "graded"]


class Assignment(BaseModel):
    assignment_id: str = Field(description="Unique assignment identifier.")
    student_id: str = Field(description="Student identifier.")
    session_id: Optional[str] = Field(
        default=None, description="Session identifier that created the assignment."
    )
    title: str = Field(description="Assignment title.")
    due_date: str = Field(
        description="Due date in ISO format, e.g., 2024-09-05T23:59:00."
    )
    status: AssignmentStatus = Field(
        default="assigned", description="Assignment state."
    )
    submission_time: Optional[str] = Field(
        default=None, description="Submission timestamp in ISO format."
    )
    notes: List[str] = Field(default_factory=list, description="Submission notes.")
    score: Optional[float] = Field(default=None, description="Assignment score.")
    feedback: Optional[str] = Field(default=None, description="Tutor feedback.")


class TutoringDB(DB):
    students: Dict[str, Student] = Field(default_factory=dict)
    sessions: Dict[str, Session] = Field(default_factory=dict)
    assignments: Dict[str, Assignment] = Field(default_factory=dict)

    @classmethod
    def load(cls, path=None) -> "TutoringDB":
        """Load the shared environment fixture, honoring a dataset override."""
        if path is None:
            path = dataset_root() / "fixtures" / "mock_lms" / "environment_db.json"
        return super().load(path)
