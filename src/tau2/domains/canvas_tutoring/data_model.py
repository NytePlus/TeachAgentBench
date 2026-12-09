"""
Canvas Tutoring Domain — Data Model

Extends the basic TutoringDB with Canvas-LMS-style entities:
  - CourseEnrollment   : student ↔ course mapping with attendance records
  - AssignmentRecord   : richer assignment with multi-week history + score
  - QuizRecord         : quiz definition with KC tags and MCQ questions
  - QuizAttempt        : per-student quiz submission with per-question answers
  - CourseSlideOutline : weekly slide outline with KC coverage
  - TutorMessage       : message sent from tutor to student (write operation)
  - AdvisorFlag        : student flagged for advisor attention (write operation)

Design philosophy (inspired by Toolathlon + tau2 ToolKitBase):
  - All entities are Pydantic models with Field(description=...) for schema clarity
  - CanvasDB inherits TutoringDB so existing tools still work
  - New entities add Canvas-style hidden state that agents must query before advising
"""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from tau2.domains.tutoring.data_model import TutoringDB

# ─────────────────────────── Attendance ───────────────────────────────────────

AttendanceStatus = Literal["present", "absent", "late", "excused"]


class AttendanceRecord(BaseModel):
    week: int = Field(description="Week number in the semester, starting from 1.")
    date: str = Field(description="Date of the class session, ISO format YYYY-MM-DD.")
    status: AttendanceStatus = Field(description="Attendance status for this session.")
    note: Optional[str] = Field(
        default=None, description="Optional note, e.g. 'reported sick'."
    )


class CourseEnrollment(BaseModel):
    enrollment_id: str = Field(
        description="Unique enrollment identifier, e.g. 'enr_abc123'."
    )
    student_id: str = Field(description="Student identifier.")
    course_id: str = Field(description="Course identifier, e.g. 'MATH101_F24'.")
    course_name: str = Field(
        description="Human-readable course name, e.g. 'Calculus I'."
    )
    enrolled_at: str = Field(description="Enrollment date in ISO format.")
    enrollment_state: Literal["active", "completed", "inactive"] = Field(
        default="active", description="Current enrollment state."
    )
    attendance: List[AttendanceRecord] = Field(
        default_factory=list,
        description="Weekly attendance records ordered by week number.",
    )
    current_grade: Optional[float] = Field(
        default=None,
        description="Current overall course grade as a percentage (0-100).",
    )
    grade_breakdown: Dict[str, float] = Field(
        default_factory=dict,
        description="Grade breakdown by component, e.g. {'assignments': 72.0, 'quizzes': 85.0, 'midterm': 78.0}.",
    )
    attendance_rate: Optional[float] = Field(
        default=None,
        description="Authoritative current attendance rate as a fraction from 0 to 1, when available from Canvas analytics.",
    )
    submission_rate: Optional[float] = Field(
        default=None,
        description="Authoritative current assignment submission rate as a fraction from 0 to 1, when available from Canvas analytics.",
    )


# ─────────────────────────── Assignments ──────────────────────────────────────

AssignmentStatus = Literal["assigned", "submitted", "graded", "overdue", "excused"]


class AssignmentGradingItem(BaseModel):
    """One question and the student's response in a submitted assignment."""

    item_number: int = Field(ge=1)
    question: str = Field(min_length=1)
    student_answer: str
    points_possible: float = Field(gt=0)
    rubric: str = Field(min_length=1)


class AssignmentRecord(BaseModel):
    assignment_id: str = Field(
        description="Unique assignment identifier, e.g. 'asgn_001'."
    )
    student_id: str = Field(description="Student identifier.")
    course_id: str = Field(description="Course identifier.")
    title: str = Field(description="Assignment title.")
    week: int = Field(description="Week the assignment was assigned.")
    due_date: str = Field(description="Due date in ISO format.")
    status: AssignmentStatus = Field(description="Current assignment status.")
    submitted_at: Optional[str] = Field(
        default=None,
        description="Submission timestamp in ISO format. None if not submitted.",
    )
    score: Optional[float] = Field(
        default=None, description="Score received (0-100). None if not graded."
    )
    max_score: float = Field(default=100.0, description="Maximum possible score.")
    feedback: Optional[str] = Field(
        default=None, description="Instructor feedback on submission."
    )
    grading_items: list[AssignmentGradingItem] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    kc_tags: List[str] = Field(
        default_factory=list,
        description="Knowledge Components this assignment covers, e.g. ['chain_rule', 'implicit_differentiation'].",
    )


# ─────────────────────────── Quizzes ──────────────────────────────────────────


class QuizQuestion(BaseModel):
    question_id: str = Field(description="Unique question identifier within a quiz.")
    kc: str = Field(description="Knowledge Component this question targets.")
    text: str = Field(description="Question text.")
    choices: Dict[str, str] = Field(
        default_factory=dict,
        description="Answer choices keyed by letter, e.g. {'A': '...', 'B': '...', 'C': '...', 'D': '...'}.",
    )
    correct_choice: Optional[str] = Field(
        default=None, description="The letter of the correct answer, e.g. 'B'."
    )
    question_type: Literal[
        "multiple_choice_question", "essay_question", "short_answer_question"
    ] = "multiple_choice_question"
    points_possible: Optional[float] = Field(default=1.0, ge=0)
    reference_answer: Optional[str] = None
    reference_analysis: Optional[str] = None
    review_status: Literal["reviewed", "needs_review"] = "reviewed"
    review_reasons: List[str] = Field(default_factory=list)
    source_number: Optional[str] = None
    source_section: Optional[str] = None
    source_line: Optional[int] = None
    assets: List[Dict] = Field(default_factory=list)


class QuizRecord(BaseModel):
    quiz_id: str = Field(description="Unique quiz identifier, e.g. 'quiz_week3_stats'.")
    course_id: str = Field(description="Course this quiz belongs to.")
    title: str = Field(description="Quiz title.")
    week: int = Field(description="Week this quiz was administered.")
    kc_focus: List[str] = Field(
        description="Knowledge Components this quiz is designed to assess."
    )
    questions: List[QuizQuestion] = Field(description="Ordered list of quiz questions.")
    max_score: Optional[float] = Field(
        description="Maximum score; null when imported point values need review."
    )
    review_status: Literal["reviewed", "needs_review"] = "reviewed"
    source_document: Optional[str] = None
    source_files: List[str] = Field(default_factory=list)
    source_markdown: Optional[str] = None
    answer_candidates: List[str] = Field(default_factory=list)
    answer_documents: List[str] = Field(default_factory=list)


class QuizAttempt(BaseModel):
    attempt_id: str = Field(description="Unique attempt identifier, e.g. 'att_abc123'.")
    student_id: str = Field(description="Student identifier.")
    quiz_id: str = Field(description="Quiz identifier.")
    course_id: str = Field(description="Course identifier.")
    submitted_at: str = Field(description="Submission timestamp in ISO format.")
    score: float = Field(description="Total score for this attempt.")
    max_score: float = Field(description="Maximum possible score for this quiz.")
    answers: Dict[str, str] = Field(
        description="Student's answers keyed by question_id, e.g. {'q1': 'A', 'q2': 'C'}."
    )
    per_kc_correct: Dict[str, bool] = Field(
        description="Whether the student answered correctly for each KC, e.g. {'chain_rule': True, 'implicit_diff': False}."
    )


# ─────────────────────────── Course Slides ────────────────────────────────────


class WeekSlideOutline(BaseModel):
    week: int = Field(description="Week number.")
    date: str = Field(description="Date of this lecture session, ISO format.")
    topics: List[str] = Field(
        description="List of topics covered in order, e.g. ['Introduction to ODEs', 'Separation of variables', 'Substitution method u=x+y']."
    )
    kc_tags: List[str] = Field(
        description="Knowledge Components introduced or reinforced, e.g. ['substitution_in_odes', 'separable_odes']."
    )
    readings: Optional[str] = Field(
        default=None, description="Assigned readings from textbook, if any."
    )


class CourseSlideOutline(BaseModel):
    course_id: str = Field(description="Course identifier.")
    course_name: str = Field(description="Human-readable course name.")
    total_weeks: int = Field(description="Total number of weeks in the course.")
    weeks: List[WeekSlideOutline] = Field(
        description="Weekly slide outlines ordered by week number."
    )


# ─────────────────────────── Tutor Actions (writable) ─────────────────────────


class TutorMessage(BaseModel):
    message_id: str = Field(description="Unique message identifier, e.g. 'msg_abc123'.")
    student_id: str = Field(description="Recipient student identifier.")
    sent_at: str = Field(description="Timestamp of when message was sent, ISO format.")
    subject: str = Field(description="Message subject line.")
    body: str = Field(description="Message body content.")


class AdvisorFlag(BaseModel):
    flag_id: str = Field(description="Unique flag identifier, e.g. 'flag_abc123'.")
    student_id: str = Field(description="Student being flagged.")
    course_id: str = Field(description="Course context for the flag.")
    flagged_at: str = Field(description="Timestamp when flag was created, ISO format.")
    urgency: Literal["low", "medium", "high"] = Field(
        description="Urgency level: 'high' for immediate risk, 'medium' for monitoring, 'low' for awareness."
    )
    reason: str = Field(
        description="Specific reason for the flag with supporting evidence, e.g. 'Attendance 30%, avg quiz score 3/10, 3 overdue assignments as of week 8'."
    )
    recommended_action: Optional[str] = Field(
        default=None,
        description="Suggested next step for the advisor, e.g. 'Schedule a meeting to discuss course withdrawal options'.",
    )


class CreatedQuiz(BaseModel):
    quiz_id: str = Field(
        description="Unique identifier for the created quiz, e.g. 'quiz_custom_abc123'."
    )
    student_id: str = Field(description="Student this quiz was created for.")
    course_id: str = Field(description="Course identifier.")
    created_at: str = Field(description="Timestamp when quiz was created, ISO format.")
    kc_targets: List[str] = Field(
        description="Knowledge Components targeted by this quiz, derived from the student's weakest KCs."
    )
    questions: List[QuizQuestion] = Field(description="Generated quiz questions.")
    title: str = Field(description="Quiz title.")


class CanvasQuiz(BaseModel):
    """Course-level quiz created via create_quiz (not student-targeted)."""

    quiz_id: str = Field(description="Unique quiz identifier.")
    course_id: str = Field(description="Course this quiz belongs to.")
    title: str = Field(description="Quiz title.")
    description: str = Field(
        default="", description="Quiz description shown to students."
    )
    quiz_type: str = Field(
        default="assignment",
        description="Quiz type: 'assignment', 'practice_quiz', etc.",
    )
    questions: List[QuizQuestion] = Field(
        default_factory=list, description="Quiz questions."
    )
    created_at: str = Field(description="Timestamp when quiz was created, ISO format.")


class Announcement(BaseModel):
    """Course-wide announcement posted via post_announcement."""

    announcement_id: str = Field(description="Unique announcement identifier.")
    course_id: str = Field(description="Course this announcement was posted to.")
    title: str = Field(description="Announcement title.")
    message: str = Field(description="Announcement body text.")
    posted_at: str = Field(description="Timestamp when posted, ISO format.")


class GradeSubmission(BaseModel):
    """Grade submission record created via submit_grade."""

    submission_id: str = Field(description="Unique submission identifier.")
    course_id: str = Field(description="Course identifier.")
    assignment_id: str = Field(description="Assignment identifier.")
    user_id: str = Field(description="Student user identifier.")
    grade: float = Field(description="Numeric grade awarded.")
    comment: Optional[str] = Field(
        default=None, description="Optional grading comment."
    )
    submitted_at: str = Field(
        description="Timestamp when grade was submitted, ISO format."
    )


class WikiPage(BaseModel):
    """Course wiki page created via create_page."""

    page_id: str = Field(description="Unique page identifier.")
    course_id: str = Field(description="Course this page belongs to.")
    title: str = Field(description="Page title.")
    body: str = Field(default="", description="Page HTML/text body.")
    published: bool = Field(
        default=False, description="Whether the page is visible to students."
    )
    created_at: str = Field(description="Timestamp when page was created, ISO format.")


class Rubric(BaseModel):
    """Grading rubric created via create_rubric."""

    rubric_id: str = Field(description="Unique rubric identifier.")
    course_id: str = Field(description="Course this rubric belongs to.")
    title: str = Field(description="Rubric title.")
    points_possible: float = Field(default=0.0, description="Total points possible.")
    criteria: List[Dict] = Field(
        default_factory=list, description="List of rubric criterion dicts."
    )
    created_at: str = Field(
        description="Timestamp when rubric was created, ISO format."
    )


class CourseModule(BaseModel):
    """Course module created via create_module."""

    module_id: str = Field(description="Unique module identifier.")
    course_id: str = Field(description="Course this module belongs to.")
    name: str = Field(description="Module name.")
    published: bool = Field(
        default=False, description="Whether the module is visible to students."
    )
    created_at: str = Field(
        description="Timestamp when module was created, ISO format."
    )


class CalendarEvent(BaseModel):
    """Calendar event created via create_calendar_event."""

    event_id: str = Field(description="Unique event identifier.")
    title: str = Field(description="Event title.")
    start_at: Optional[str] = Field(
        default=None, description="Start datetime, ISO format."
    )
    end_at: Optional[str] = Field(default=None, description="End datetime, ISO format.")
    description: str = Field(default="", description="Event description.")
    context_code: str = Field(
        default="", description="Canvas context code, e.g. 'course_STAT201_F24'."
    )
    created_at: str = Field(description="Timestamp when event was created, ISO format.")


# ─────────────────────────── Canvas DB ────────────────────────────────────────


class CanvasDB(TutoringDB):
    """
    Extended TutoringDB with Canvas-style LMS data.

    Adds:
      - enrollments        : student ↔ course mappings with attendance history
      - assignment_records : per-student per-course assignments with submission + grade history
      - quiz_records       : quiz definitions with questions and KC tags
      - quiz_attempts      : student quiz submissions with per-KC breakdown
      - slide_outlines     : weekly lecture content per course
      - messages           : tutor → student messages (write operation)
      - advisor_flags      : at-risk student flags (write operation)
      - created_quizzes    : personalized student-targeted quizzes (write operation)
      - course_quizzes     : course-level quizzes created via create_quiz (write operation)
      - announcements      : course-wide announcements (write operation)
      - grade_submissions  : grade submissions from submit_grade (write operation)
      - pages              : wiki pages created via create_page (write operation)
      - rubrics            : grading rubrics created via create_rubric (write operation)
      - modules            : course modules created via create_module (write operation)
      - calendar_events    : calendar events created via create_calendar_event (write operation)
    """

    # key: enrollment_id
    enrollments: Dict[str, CourseEnrollment] = Field(default_factory=dict)

    # key: assignment_id
    assignment_records: Dict[str, AssignmentRecord] = Field(default_factory=dict)

    # key: quiz_id
    quiz_records: Dict[str, QuizRecord] = Field(default_factory=dict)

    # key: attempt_id
    quiz_attempts: Dict[str, QuizAttempt] = Field(default_factory=dict)

    # key: course_id
    slide_outlines: Dict[str, CourseSlideOutline] = Field(default_factory=dict)

    # key: message_id
    messages: Dict[str, TutorMessage] = Field(default_factory=dict)

    # key: flag_id
    advisor_flags: Dict[str, AdvisorFlag] = Field(default_factory=dict)

    # key: quiz_id (student-targeted quizzes from create_targeted_quiz)
    created_quizzes: Dict[str, CreatedQuiz] = Field(default_factory=dict)

    # key: quiz_id (course-level quizzes from create_quiz)
    course_quizzes: Dict[str, CanvasQuiz] = Field(default_factory=dict)

    # key: announcement_id
    announcements: Dict[str, Announcement] = Field(default_factory=dict)

    # key: submission_id (grade submissions from submit_grade / submit_grades_batch)
    grade_submissions: Dict[str, GradeSubmission] = Field(default_factory=dict)

    # key: page_id (wiki pages from create_page)
    pages: Dict[str, WikiPage] = Field(default_factory=dict)

    # key: rubric_id (rubrics from create_rubric)
    rubrics: Dict[str, Rubric] = Field(default_factory=dict)

    # key: module_id (modules from create_module)
    modules: Dict[str, CourseModule] = Field(default_factory=dict)

    # key: event_id (calendar events from create_calendar_event)
    calendar_events: Dict[str, CalendarEvent] = Field(default_factory=dict)
