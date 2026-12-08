"""
Canvas Tutoring Domain — Tools

READ tools (query Canvas LMS state):
  1. get_student_info             — student profile from TutoringDB
  2. get_enrollment               — course enrollment with attendance history
  3. get_assignment_history       — all assignments for a student in a course
  4. get_quiz_attempts            — quiz attempts with per-question answers
  4b. get_quiz_submissions        — class-wide submissions for a quiz (all students)
  5. get_course_slide_outline     — weekly topics and KC tags for a course
  6. get_grade_report             — current grade + component breakdown
  7. list_quiz_questions          — quiz questions with KC metadata (question_name)
  8. get_student_activity         — page views and participation data for a student
  9. get_student_assignments_analytics — per-assignment analytics for a student

  Note: get_kc_mastery_summary and get_at_risk_summary have been removed as
  agent-facing tools since Canvas LMS has no such native API endpoints.
  Agents should derive KC gaps from list_quiz_questions + get_quiz_attempts,
  and risk level from get_grade_report + get_enrollment + get_assignment_history.

WRITE tools (modify Canvas LMS state — verifiable outputs):
  10. send_message / send_canvas_message — send a Canvas inbox message, store in DB
  11. create_quiz                        — create a quiz (use student name/ID in title
                                          to personalise; Canvas has no targeted-quiz API)

  Note: flag_for_advisor and create_targeted_quiz have been removed as agent-facing
  tools. Agents should alert advisors via send_canvas_message. Canvas has no native
  advisor-flag or student-targeted-quiz API.
"""

import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from tau2.domains.canvas_tutoring.data_model import (
    AdvisorFlag,
    Announcement,
    CalendarEvent,
    CanvasDB,
    CanvasQuiz,
    CourseModule,
    CreatedQuiz,
    GradeSubmission,
    QuizQuestion,
    Rubric,
    TutorMessage,
    WikiPage,
)
from tau2.domains.edu_agent.utils import DOCS_WORKSPACE, SLIDES_WORKSPACE
from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool


def _normalize_assertion_text(value) -> str:
    """Normalize educational artifact text for robust keyword assertions."""
    text = str(value or "").lower()
    text = re.sub(r"\\+frac\s*\{\s*dy\s*\}\s*\{\s*dx\s*\}", " dy/dx derivative ", text)
    text = text.replace("\\frac{dy}{dx}", " dy/dx derivative ")
    text = text.replace("d y / d x", "dy/dx")
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9/%]+", " ", text)
    return " ".join(text.split())


def _id_eq(a, b) -> bool:
    """Case-insensitive identifier comparison for SCORING assertions.

    Canvas identifiers (student_id, course_id, advisor recipient ids) are not
    meaningfully case-sensitive in this mock; scoring should not fail correct work
    over casing (e.g. advisor_ECON101 vs advisor_econ101). Used only in assert_*
    scoring helpers, not in agent-facing data getters."""
    return str(a or "").lower() == str(b or "").lower()


def _contains_keyword(text: str, keyword) -> bool:
    raw_text = str(text or "").lower()
    raw_keyword = str(keyword or "").lower()
    if not raw_keyword:
        return False
    if raw_keyword in raw_text or _normalize_assertion_text(
        raw_keyword
    ) in _normalize_assertion_text(raw_text):
        return True
    ratio_match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", raw_keyword)
    if ratio_match:
        numerator, denominator = ratio_match.groups()
        ratio_patterns = [
            rf"\b{re.escape(numerator)}\s*/\s*{re.escape(denominator)}\b",
            rf"\b{re.escape(numerator)}\s+(?:correct\s+)?(?:out\s+of|of)\s+{re.escape(denominator)}\b",
        ]
        return any(re.search(pattern, raw_text) for pattern in ratio_patterns)
    number_match = re.fullmatch(r"\s*\d+(?:\.\d+)?%?\s*", raw_keyword)
    if number_match and "." in raw_keyword:
        keyword_has_percent = "%" in raw_keyword
        target = float(raw_keyword.strip().rstrip("%"))
        for observed in re.findall(r"\b\d+(?:\.\d+)?\s*%?", raw_text):
            observed_has_percent = "%" in observed
            observed_value = float(observed.rstrip("%"))
            if keyword_has_percent and not observed_has_percent and observed_value <= 1:
                observed_value *= 100
            if abs(observed_value - target) <= 0.5:
                return True
    return False


class CanvasTools(ToolKitBase):
    db: CanvasDB

    def __init__(self, db: CanvasDB) -> None:
        super().__init__(db)
        self._seq = 0  # monotonic counter for deterministic IDs and timestamps
        self._student_access_log: list = []  # tracks per-student analytics calls

    # ── helpers ──────────────────────────────────────────────────────────────

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _make_id(self, prefix: str = "x") -> str:
        n = self._next_seq()
        return f"{prefix}_{n:08x}"

    def _now_iso(self) -> str:
        # Deterministic timestamp: fixed base + seq minutes, so replays match
        n = self._next_seq()
        base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        return (base + timedelta(minutes=n)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _require_student(self, student_id: str):
        if student_id not in self.db.students:
            raise ValueError(f"Student '{student_id}' not found.")
        return self.db.students[student_id]

    def _require_enrollment(self, student_id: str, course_id: str):
        for enr in self.db.enrollments.values():
            if enr.student_id == student_id and enr.course_id == course_id:
                return enr
        raise ValueError(
            f"No enrollment found for student '{student_id}' in course '{course_id}'."
        )

    # ── READ tools ────────────────────────────────────────────────────────────

    def _get_student_info(self, student_id: str):
        """
        Retrieve basic student profile information (name, contact, goals, learning
        preferences).  Use this as a first step before querying course-specific data.

        Args:
            student_id: The unique student identifier, e.g. 'stu_001'.

        Returns:
            Student profile object.
        """
        return self._require_student(student_id)

    @is_tool(ToolType.READ)
    def get_enrollment(self, student_id: str, course_id: str):
        """
        Retrieve a student's course enrollment record, including attendance history
        (week-by-week present / absent / late / excused), current overall grade, and
        grade breakdown by component.

        Args:
            student_id: The unique student identifier.
            course_id:  The course identifier, e.g. 'MATH101_F24'.

        Returns:
            CourseEnrollment object with attendance list and grade fields.
        """
        self._student_access_log.append(
            {
                "student_id": student_id,
                "course_id": course_id,
                "method": "get_enrollment",
            }
        )
        return self._require_enrollment(student_id, course_id)

    def _get_assignment_history(self, student_id: str, course_id: str):
        """
        Retrieve all assignment records for a student in a specific course.  Each
        record shows the title, week, due date, submission status, score, and any
        instructor feedback.

        Args:
            student_id: The unique student identifier.
            course_id:  The course identifier.

        Returns:
            List of AssignmentRecord objects ordered by week.
        """
        self._student_access_log.append(
            {
                "student_id": student_id,
                "course_id": course_id,
                "method": "get_assignment_history",
            }
        )
        records = [
            a
            for a in self.db.assignment_records.values()
            if a.student_id == student_id and a.course_id == course_id
        ]
        return sorted(records, key=lambda r: r.week)

    def _get_quiz_attempts(
        self,
        student_id: str,
        course_id: str,
        quiz_id: Optional[str] = None,
    ):
        """
        Retrieve quiz attempt records for a student.  Each attempt includes the score,
        per-question answers, and a per-KC correctness breakdown — revealing which
        Knowledge Components the student has and has not mastered.

        Args:
            student_id: The unique student identifier.
            course_id:  Filter to attempts in this course.
            quiz_id:    Optional — if provided, return only attempts for that quiz.

        Returns:
            List of QuizAttempt objects ordered by submission time.
        """
        self._student_access_log.append(
            {
                "student_id": student_id,
                "course_id": course_id,
                "method": "get_quiz_attempts",
            }
        )
        attempts = [
            a
            for a in self.db.quiz_attempts.values()
            if a.student_id == student_id
            and a.course_id == course_id
            and (quiz_id is None or a.quiz_id == quiz_id)
        ]
        return sorted(attempts, key=lambda a: a.submitted_at)

    @is_tool(ToolType.READ)
    def get_quiz_submissions(self, course_id: str, quiz_id: str) -> List[Dict]:
        """
        Get all student submissions for a specific quiz in a course.

        Returns a list of per-student submission summaries, including score,
        max score, per-KC correctness, and submission time. Useful for class-level
        analysis: comparing pre-quiz and post-quiz scores to compute learning gain,
        or identifying which students performed poorly on a given quiz.

        Canvas API: GET /api/v1/courses/:course_id/quizzes/:quiz_id/submissions

        Args:
            course_id: The course identifier, e.g. 'CALC101_F24'.
            quiz_id:   The quiz identifier, e.g. 'quiz_calc10_w12'.

        Returns:
            List of submission dicts with keys:
              student_id, quiz_id, course_id, score, max_score,
              per_kc_correct, submitted_at.
        """
        self._student_access_log.append(
            {
                "course_id": course_id,
                "quiz_id": quiz_id,
                "method": "get_quiz_submissions",
            }
        )
        submissions = []
        for attempt in self.db.quiz_attempts.values():
            if attempt.quiz_id == quiz_id and attempt.course_id == course_id:
                submissions.append(
                    {
                        "student_id": attempt.student_id,
                        "quiz_id": quiz_id,
                        "course_id": course_id,
                        "score": attempt.score,
                        "max_score": attempt.max_score,
                        "per_kc_correct": attempt.per_kc_correct,
                        "submitted_at": attempt.submitted_at,
                    }
                )
                # Reading quiz submissions exposes each student's per-KC data, so
                # record per-student access too — otherwise assert_student_data_accessed
                # (which keys on student_id) misses agents that diagnosed via the
                # class-level submissions endpoint rather than a per-student tool.
                self._student_access_log.append(
                    {
                        "student_id": attempt.student_id,
                        "course_id": course_id,
                        "method": "get_quiz_submissions",
                    }
                )
        return sorted(submissions, key=lambda s: s["student_id"])

    @is_tool(ToolType.READ)
    def list_quiz_questions(self, quiz_id: str) -> List[Dict]:
        """
        List all questions in a quiz, including the question_name field which
        instructors use to tag the Knowledge Component each question targets.

        Use this together with get_quiz_attempts to identify which KCs a
        student is struggling with: match per-question answers to question KC tags.

        Canvas API: GET /api/v1/courses/:course_id/quizzes/:quiz_id/questions

        Args:
            quiz_id: The quiz identifier.

        Returns:
            List of question dicts with id, question_name (KC tag), question_text,
            question_type, points_possible, answers.
        """
        self._student_access_log.append(
            {"quiz_id": quiz_id, "method": "list_quiz_questions"}
        )
        record = self.db.quiz_records.get(quiz_id)
        if record is None:
            return []
        return [
            {
                "id": q.question_id,
                "question_name": q.kc,
                "question_text": q.text,
                "question_type": q.question_type,
                "points_possible": q.points_possible,
                "review_status": q.review_status,
                "assets": q.assets,
                "answers": [
                    {
                        "id": letter,
                        "text": text,
                        "weight": (100 if letter == q.correct_choice else 0)
                        if q.correct_choice is not None
                        else None,
                    }
                    for letter, text in q.choices.items()
                ],
            }
            for q in record.questions
        ]

    def _get_kc_mastery_summary(self, student_id: str, course_id: str):
        """
        Internal helper: compute KC mastery from per_kc_correct fields.

        NOT exposed as an agent tool — Canvas LMS has no KC mastery endpoint.
        Agents should call list_quiz_questions to get KC tags, then get_quiz_attempts
        to get per-question answers, and aggregate manually.
        """
        self._student_access_log.append(
            {
                "student_id": student_id,
                "course_id": course_id,
                "method": "get_kc_mastery_summary",
            }
        )
        attempts = [
            a
            for a in self.db.quiz_attempts.values()
            if a.student_id == student_id and a.course_id == course_id
        ]
        summary: Dict[str, Dict] = {}
        for attempt in attempts:
            for kc, correct in attempt.per_kc_correct.items():
                if kc not in summary:
                    summary[kc] = {"attempts": 0, "correct": 0, "mastery": 0.0}
                summary[kc]["attempts"] += 1
                if correct:
                    summary[kc]["correct"] += 1
        for kc, data in summary.items():
            data["mastery"] = (
                round(data["correct"] / data["attempts"], 3)
                if data["attempts"] > 0
                else 0.0
            )
        return summary

    @is_tool(ToolType.READ)
    def get_course_slide_outline(
        self,
        course_id: str,
        week: Optional[int] = None,
    ):
        """
        Retrieve the weekly lecture outline for a course, showing the topics covered
        and Knowledge Components introduced or reinforced each week.

        Args:
            course_id: The course identifier.
            week:      Optional week number (1-indexed).  If omitted, returns all weeks.

        Returns:
            CourseSlideOutline object (all weeks) or a single WeekSlideOutline if
            *week* is specified.
        """
        if course_id not in self.db.slide_outlines:
            raise ValueError(f"No slide outline found for course '{course_id}'.")
        outline = self.db.slide_outlines[course_id]
        if week is None:
            return outline
        for w in outline.weeks:
            if w.week == week:
                return w
        raise ValueError(f"Week {week} not found in outline for course '{course_id}'.")

    def _get_grade_report(self, student_id: str, course_id: str):
        """
        Retrieve the student's current overall grade and grade breakdown by component
        (e.g. assignments, quizzes, midterm, final) for a course.

        Args:
            student_id: The unique student identifier.
            course_id:  The course identifier.

        Returns:
            Dict with keys 'current_grade' (float or None), 'grade_breakdown'
            (dict component → float), and 'enrollment_state'.
        """
        self._student_access_log.append(
            {
                "student_id": student_id,
                "course_id": course_id,
                "method": "get_grade_report",
            }
        )
        enr = self._require_enrollment(student_id, course_id)
        return {
            "current_grade": enr.current_grade,
            "grade_breakdown": enr.grade_breakdown,
            "enrollment_state": enr.enrollment_state,
        }

    @is_tool(ToolType.READ)
    def get_student_activity(self, student_id: str, course_id: str) -> Dict:
        """
        Get activity data for a student in a course: attendance history, participation
        count, and last-access summary.

        Canvas API: GET /api/v1/courses/:course_id/analytics/users/:student_id/activity

        Args:
            student_id: The unique student identifier.
            course_id:  The course identifier.

        Returns:
            Dict with 'student_id', 'course_id', 'page_views' (attendance-derived proxy),
            'participations' (list of dated attendance events), 'attendance_rate'.
        """
        self._student_access_log.append(
            {
                "student_id": student_id,
                "course_id": course_id,
                "method": "get_student_activity",
            }
        )
        enr = next(
            (
                e
                for e in self.db.enrollments.values()
                if e.student_id == student_id and e.course_id == course_id
            ),
            None,
        )
        if enr is None:
            return {
                "student_id": student_id,
                "course_id": course_id,
                "page_views": {},
                "participations": [],
            }

        page_views: Dict[str, int] = {}
        participations = []
        present_count = 0
        for att in enr.attendance:
            if att.status in ("present", "late"):
                page_views[att.date] = page_views.get(att.date, 0) + 3
                participations.append(
                    {
                        "created_at": att.date,
                        "url": f"/courses/{course_id}",
                        "status": att.status,
                    }
                )
                present_count += 1
        total = len(enr.attendance)
        stored_attendance_rate = getattr(enr, "attendance_rate", None)
        attendance_rate = (
            round(stored_attendance_rate, 3)
            if stored_attendance_rate is not None
            else round(present_count / total, 3)
            if total
            else None
        )
        return {
            "student_id": student_id,
            "course_id": course_id,
            "page_views": page_views,
            "participations": participations,
            "attendance_rate": attendance_rate,
        }

    @is_tool(ToolType.READ)
    def get_student_assignments_analytics(
        self, student_id: str, course_id: str
    ) -> List[Dict]:
        """
        Get per-assignment analytics for a student: submission status, score, due date,
        and on-time/late/missing classification.

        Canvas API: GET /api/v1/courses/:course_id/analytics/users/:student_id/assignments

        Args:
            student_id: The unique student identifier.
            course_id:  The course identifier.

        Returns:
            List of assignment analytics dicts with assignment_id, title, due_at,
            submitted (bool), score, max_score, submission_date, status.
        """
        self._student_access_log.append(
            {
                "student_id": student_id,
                "course_id": course_id,
                "method": "get_student_assignments_analytics",
            }
        )
        records = [
            r
            for r in self.db.assignment_records.values()
            if r.student_id == student_id and r.course_id == course_id
        ]
        return [
            {
                "assignment_id": r.assignment_id,
                "title": r.title,
                "due_at": r.due_date,
                "score": r.score,
                "max_score": r.max_score,
                "submitted": r.submitted_at is not None,
                "submission_date": r.submitted_at,
                "status": r.status,
            }
            for r in records
        ]

    def _get_at_risk_summary(self, student_id: str, course_id: str):
        """
        Internal helper: compute at-risk summary from enrollment data.

        NOT exposed as an agent tool — Canvas LMS has no at-risk summary endpoint.
        Agents should derive risk level from get_enrollment (attendance),
        get_assignment_history (submission rate), get_grade_report (grades),
        and get_student_assignments_analytics (on-time/late/missing breakdown).
        """
        self._student_access_log.append(
            {
                "student_id": student_id,
                "course_id": course_id,
                "method": "get_at_risk_summary",
            }
        )
        enr = self._require_enrollment(student_id, course_id)

        # Attendance
        total_sessions = len(enr.attendance)
        present_count = sum(
            1 for a in enr.attendance if a.status in ("present", "late")
        )
        stored_attendance_rate = getattr(enr, "attendance_rate", None)
        attendance_rate = (
            round(stored_attendance_rate, 3)
            if stored_attendance_rate is not None
            else round(present_count / total_sessions, 3)
            if total_sessions
            else None
        )

        # Assignments
        assignments = [
            a
            for a in self.db.assignment_records.values()
            if a.student_id == student_id and a.course_id == course_id
        ]
        total_asgn = len(assignments)
        submitted = sum(
            1 for a in assignments if a.status in ("submitted", "graded", "excused")
        )
        overdue = sum(1 for a in assignments if a.status == "overdue")
        submission_rate = round(submitted / total_asgn, 3) if total_asgn else None

        # Quiz performance
        attempts = [
            a
            for a in self.db.quiz_attempts.values()
            if a.student_id == student_id and a.course_id == course_id
        ]
        if attempts:
            avg_quiz_pct = round(
                sum(a.score / a.max_score for a in attempts) / len(attempts), 3
            )
            avg_quiz_score = round(sum(a.score for a in attempts) / len(attempts), 2)
        else:
            avg_quiz_pct = None
            avg_quiz_score = None

        # Risk level heuristic
        risk_score = 0
        if attendance_rate is not None and attendance_rate < 0.5:
            risk_score += 2
        elif attendance_rate is not None and attendance_rate < 0.7:
            risk_score += 1
        if submission_rate is not None and submission_rate < 0.5:
            risk_score += 2
        elif submission_rate is not None and submission_rate < 0.7:
            risk_score += 1
        if avg_quiz_pct is not None and avg_quiz_pct < 0.4:
            risk_score += 2
        elif avg_quiz_pct is not None and avg_quiz_pct < 0.6:
            risk_score += 1
        if enr.current_grade is not None and enr.current_grade < 50:
            risk_score += 2
        elif enr.current_grade is not None and enr.current_grade < 65:
            risk_score += 1

        if risk_score >= 5:
            risk_level = "high"
        elif risk_score >= 2:
            risk_level = "medium"
        else:
            risk_level = "low"

        return {
            "attendance_rate": attendance_rate,
            "submission_rate": submission_rate,
            "avg_quiz_score": avg_quiz_score,
            "avg_quiz_pct": avg_quiz_pct,
            "current_grade": enr.current_grade,
            "overdue_count": overdue,
            "risk_level": risk_level,
        }

    # ── WRITE tools ───────────────────────────────────────────────────────────

    def _create_targeted_quiz(
        self,
        student_id: str,
        course_id: str,
        title: str,
        kc_targets: List[str],
        questions: List[dict],
    ) -> "CreatedQuiz":
        """
        Internal: store a targeted-quiz record in the sidecar DB.

        NOT exposed as an agent tool — Canvas has no native targeted-quiz API.
        Agents should use create_quiz with the student's name/ID in the title.
        Kept for backward-compatibility of assert_targeted_quiz_created.
        """
        self._require_student(student_id)
        parsed_questions = [
            QuizQuestion(
                question_id=q.get("question_id", f"q{i + 1}"),
                kc=q.get("kc", q.get("bloom_level", "general")),
                text=q.get("text", q.get("question_text", "")),
                choices=q.get("choices", {"A": "", "B": "", "C": "", "D": ""}),
                correct_choice=q.get("correct_choice", "A"),
            )
            for i, q in enumerate(questions)
        ]
        quiz_id = self._make_id("quiz_custom")
        quiz = CreatedQuiz(
            quiz_id=quiz_id,
            student_id=student_id,
            course_id=course_id,
            created_at=self._now_iso(),
            kc_targets=kc_targets,
            questions=parsed_questions,
            title=title,
        )
        self.db.created_quizzes[quiz_id] = quiz
        return quiz

    @is_tool(ToolType.WRITE)
    def send_message(
        self,
        student_id: str,
        subject: str,
        body: str,
    ) -> TutorMessage:
        """
        Send a Canvas Inbox message to a student (or advisor) and record it.

        Use this to:
          - Follow up after identifying a student concern (missed sessions, low grades)
          - Alert the course advisor about an at-risk student (include student ID +
            evidence in the message body)
          - Share study resources or encouragement with a student
          - Request a check-in meeting

        Canvas API: POST /api/v1/conversations

        Args:
            student_id: Recipient identifier (student ID or advisor user ID).
            subject:    Message subject line (short, descriptive).
            body:       Full message body with supporting evidence if alerting advisor.

        Returns:
            TutorMessage object stored in DB.
        """
        self._require_student(student_id)
        msg_id = self._make_id("msg")
        message = TutorMessage(
            message_id=msg_id,
            student_id=student_id,
            sent_at=self._now_iso(),
            subject=subject,
            body=body,
        )
        self.db.messages[msg_id] = message
        return message

    def _flag_for_advisor(
        self,
        student_id: str,
        course_id: str,
        urgency: str,
        reason: str,
        recommended_action: Optional[str] = None,
    ) -> "AdvisorFlag":
        """
        Internal: store an advisor flag in the sidecar DB.

        NOT exposed as an agent tool — Canvas has no native advisor-flag API.
        Agents should alert advisors by sending a Canvas Inbox message via
        send_message / send_canvas_message with the student_id and evidence in the body.
        Kept for backward-compatibility of assert_advisor_flagged.
        """
        self._require_student(student_id)
        if urgency not in ("low", "medium", "high"):
            raise ValueError("urgency must be 'low', 'medium', or 'high'.")
        flag_id = self._make_id("flag")
        flag = AdvisorFlag(
            flag_id=flag_id,
            student_id=student_id,
            course_id=course_id,
            flagged_at=self._now_iso(),
            urgency=urgency,
            reason=reason,
            recommended_action=recommended_action,
        )
        self.db.advisor_flags[flag_id] = flag
        return flag

    # ── Additional WRITE tools (match CanvasHTTPTools API) ────────────────────

    @is_tool(ToolType.WRITE)
    def submit_grade(
        self,
        course_id: str,
        assignment_id: str,
        user_id: str,
        grade: float,
        comment: Optional[str] = None,
    ) -> Dict:
        """
        Submit (or update) a grade for one student's assignment.

        Args:
            course_id:     Canvas course ID.
            assignment_id: Canvas assignment ID.
            user_id:       Student user ID.
            grade:         Numeric grade (0 to assignment's points_possible).
            comment:       Optional grading comment shown to the student.

        Returns:
            Grade submission record.
        """
        sub_id = self._make_id("gsub")
        submission = GradeSubmission(
            submission_id=sub_id,
            course_id=course_id,
            assignment_id=assignment_id,
            user_id=user_id,
            grade=grade,
            comment=comment,
            submitted_at=self._now_iso(),
        )
        self.db.grade_submissions[sub_id] = submission
        return submission.model_dump()

    @is_tool(ToolType.WRITE)
    def submit_grades_batch(
        self,
        course_id: str,
        assignment_id: str,
        grades: List[Dict],
    ) -> List[Dict]:
        """
        Submit grades for multiple students in one operation.

        Args:
            course_id:     Canvas course ID.
            assignment_id: Canvas assignment ID.
            grades:        List of dicts, each with 'user_id' (str), 'grade' (float),
                           and optional 'comment' (str).

        Returns:
            List of grade submission records.
        """
        results = []
        for entry in grades:
            results.append(
                self.submit_grade(
                    course_id,
                    assignment_id,
                    entry["user_id"],
                    entry["grade"],
                    entry.get("comment"),
                )
            )
        return results

    @is_tool(ToolType.WRITE)
    def create_quiz(
        self,
        course_id: str,
        title: str,
        questions: List[Dict],
        description: str = "",
        quiz_type: str = "assignment",
        time_limit: Optional[int] = None,
    ) -> Dict:
        """
        Create a new quiz in Canvas for a course.

        Each question dict should have:
          - question_text  (str)   — question stem
          - choices        (dict)  — {'A': '...', 'B': '...', 'C': '...', 'D': '...'}
          - correct_choice (str)   — letter of the correct answer

        Args:
            course_id:    Canvas course ID.
            title:        Quiz title.
            questions:    List of question dicts.
            description:  Optional description.
            quiz_type:    'assignment', 'practice_quiz', or 'graded_survey'.
            time_limit:   Optional time limit in minutes.

        Returns:
            Created quiz record.
        """
        quiz_id = self._make_id("quiz")
        parsed_questions = []
        for i, question_dict in enumerate(questions):
            choices = question_dict.get("choices")
            if not choices and isinstance(question_dict.get("answers"), list):
                letters = "ABCDEFGHIJ"
                choices = {
                    letters[j]: str(answer.get("text", ""))
                    for j, answer in enumerate(question_dict.get("answers", []))
                    if j < len(letters)
                }
            if not choices:
                choices = {"A": "", "B": "", "C": "", "D": ""}
            correct_choice = question_dict.get("correct_choice")
            if not correct_choice and isinstance(question_dict.get("answers"), list):
                letters = "ABCDEFGHIJ"
                correct_choice = "A"
                for j, answer in enumerate(question_dict.get("answers", [])):
                    if answer.get("weight", 0) == 100 and j < len(letters):
                        correct_choice = letters[j]
                        break
            if not correct_choice:
                correct_choice = "A"
            kc_targets = (
                question_dict.get("kc_targets")
                or question_dict.get("kcs")
                or question_dict.get("focus_kcs")
                or []
            )
            if isinstance(kc_targets, str):
                kc_targets = [kc_targets]
            kc_value = question_dict.get("kc") or (
                kc_targets[0]
                if kc_targets
                else question_dict.get("bloom_level", "general")
            )
            question_text = " ".join(
                str(part)
                for part in [
                    question_dict.get("question_name", ""),
                    question_dict.get("question_text", question_dict.get("text", "")),
                    question_dict.get("description", ""),
                    " ".join(str(kc) for kc in kc_targets),
                ]
                if part
            )
            parsed_questions.append(
                QuizQuestion(
                    question_id=question_dict.get("question_id", f"q{i + 1}"),
                    kc=str(kc_value),
                    text=question_text,
                    choices=choices,
                    correct_choice=correct_choice,
                )
            )
        quiz = CanvasQuiz(
            quiz_id=quiz_id,
            course_id=course_id,
            title=title,
            description=description,
            quiz_type=quiz_type,
            questions=parsed_questions,
            created_at=self._now_iso(),
        )
        self.db.course_quizzes[quiz_id] = quiz
        return {
            "id": quiz_id,
            "title": title,
            "course_id": course_id,
            "question_count": len(parsed_questions),
        }

    @is_tool(ToolType.WRITE)
    def post_announcement(
        self,
        course_id: str,
        title: str,
        message: str,
    ) -> Dict:
        """
        Post a course-wide announcement visible to all students.

        Args:
            course_id: Canvas course ID.
            title:     Announcement title.
            message:   Announcement body text.

        Returns:
            Created announcement record.
        """
        ann_id = self._make_id("ann")
        announcement = Announcement(
            announcement_id=ann_id,
            course_id=course_id,
            title=title,
            message=message,
            posted_at=self._now_iso(),
        )
        self.db.announcements[ann_id] = announcement
        return announcement.model_dump()

    @is_tool(ToolType.WRITE)
    def create_page(
        self,
        course_id: str,
        title: str,
        body: str,
        published: bool = False,
    ) -> Dict:
        """
        Create a new wiki page in a course.

        Args:
            course_id:  Canvas course ID.
            title:      Page title.
            body:       Page HTML or plain-text content.
            published:  Whether the page is immediately visible to students.

        Returns:
            Created page record with page_id, title, course_id.
        """
        page_id = self._make_id("page")
        page = WikiPage(
            page_id=page_id,
            course_id=course_id,
            title=title,
            body=body,
            published=published,
            created_at=self._now_iso(),
        )
        self.db.pages[page_id] = page
        return {
            "page_id": page_id,
            "title": title,
            "course_id": course_id,
            "published": published,
        }

    @is_tool(ToolType.WRITE)
    def create_rubric(
        self,
        course_id: str,
        title: str,
        criteria: List[Dict],
        points_possible: float = 0.0,
    ) -> Dict:
        """
        Create a grading rubric for a course assignment.

        Each criterion dict should have:
          - 'description' (str)   — name of the criterion
          - 'points'      (float) — max points for this criterion
          - 'ratings'     (list)  — optional list of rating levels

        Args:
            course_id:       Canvas course ID.
            title:           Rubric title.
            criteria:        List of criterion dicts.
            points_possible: Total points possible (sum of criteria points).

        Returns:
            Created rubric record.
        """
        if points_possible in (None, 0.0):
            points_possible = sum(float(c.get("points", 0) or 0) for c in criteria)
        rubric_id = self._make_id("rubric")
        rubric = Rubric(
            rubric_id=rubric_id,
            course_id=course_id,
            title=title,
            points_possible=points_possible,
            criteria=criteria,
            created_at=self._now_iso(),
        )
        self.db.rubrics[rubric_id] = rubric
        return {
            "rubric_id": rubric_id,
            "title": title,
            "course_id": course_id,
            "points_possible": points_possible,
        }

    @is_tool(ToolType.WRITE)
    def create_module(
        self,
        course_id: str,
        name: str,
        published: bool = False,
    ) -> Dict:
        """
        Create a course module to organise content into sequential units.

        Args:
            course_id:  Canvas course ID.
            name:       Module name (e.g. 'Week 5: Hypothesis Testing').
            published:  Whether the module is immediately visible to students.

        Returns:
            Created module record with module_id and name.
        """
        module_id = self._make_id("module")
        module = CourseModule(
            module_id=module_id,
            course_id=course_id,
            name=name,
            published=published,
            created_at=self._now_iso(),
        )
        self.db.modules[module_id] = module
        return {
            "module_id": module_id,
            "name": name,
            "course_id": course_id,
            "published": published,
        }

    @is_tool(ToolType.WRITE)
    def create_calendar_event(
        self,
        title: str,
        start_at: str,
        end_at: str,
        course_id: Optional[str] = None,
        description: str = "",
    ) -> Dict:
        """
        Create a calendar event, optionally linked to a course.

        Args:
            title:       Event title (e.g. 'Office Hours', 'Review Session').
            start_at:    Start datetime in ISO format (e.g. '2024-11-15T14:00:00').
            end_at:      End datetime in ISO format.
            course_id:   Optional course ID to link the event to.
            description: Optional event description.

        Returns:
            Created calendar event record.
        """
        event_id = self._make_id("event")
        context_code = f"course_{course_id}" if course_id else ""
        event = CalendarEvent(
            event_id=event_id,
            title=title,
            start_at=start_at,
            end_at=end_at,
            description=description,
            context_code=context_code,
            created_at=self._now_iso(),
        )
        self.db.calendar_events[event_id] = event
        return {
            "event_id": event_id,
            "title": title,
            "start_at": start_at,
            "end_at": end_at,
            "course_id": course_id,
        }

    @is_tool(ToolType.WRITE)
    def send_canvas_message(
        self,
        recipient_ids: List[str],
        subject: str,
        body: str,
    ) -> Dict:
        """
        Send a private Canvas Inbox message to one or more users.

        Args:
            recipient_ids: List of Canvas user IDs (strings).
            subject:       Message subject line.
            body:          Message body text.

        Returns:
            Created message record (one per recipient).
        """
        results = []
        for recipient_id in recipient_ids:
            msg_id = self._make_id("msg")
            message = TutorMessage(
                message_id=msg_id,
                student_id=recipient_id,
                sent_at=self._now_iso(),
                subject=subject,
                body=body,
            )
            self.db.messages[msg_id] = message
            results.append(message.model_dump())
        return results[0] if len(results) == 1 else results

    # ── Additional READ tools (match CanvasHTTPTools API) ─────────────────────

    @is_tool(ToolType.READ)
    def list_messages(self, course_id: Optional[str] = None) -> List[Dict]:
        """
        List all Canvas Inbox messages (sent and received).

        Returns messages sorted by sent_at descending (most recent first).
        Use this to check for unread student messages, grade disputes, or
        other pending communications before performing end-of-task wrap-up.

        Args:
            course_id: If provided, filter messages to those tagged with this
                       course. If omitted, returns all messages in the inbox.

        Returns:
            List of message records with keys: message_id, student_id,
            subject, body, sent_at.
        """
        msgs = list(self.db.messages.values())
        if course_id is not None:
            # Filter messages that contain the course_id in body or subject
            # (since TutorMessage has no course_id field, fall back to keyword match)
            filtered = []
            for m in msgs:
                if course_id in (m.body or "") or course_id in (m.subject or ""):
                    filtered.append(m)
            msgs = filtered
        msgs.sort(key=lambda m: m.sent_at or "", reverse=True)
        return [m.model_dump() for m in msgs]

    @is_tool(ToolType.READ)
    def list_assignments(self, course_id: str) -> List[Dict]:
        """
        List all assignments in a course.

        Args:
            course_id: The Canvas course ID.

        Returns:
            List of assignment records with id, name, due_date, status info.
        """
        assignments = [
            a for a in self.db.assignment_records.values() if a.course_id == course_id
        ]
        seen_titles = {}
        result = []
        for a in assignments:
            key = a.assignment_id
            if key not in seen_titles:
                seen_titles[key] = True
                result.append(
                    {
                        "id": a.assignment_id,
                        "name": a.title,
                        "due_at": a.due_date,
                        "points_possible": a.max_score,
                        "submission_types": ["online_upload"],
                    }
                )
        return result

    @is_tool(ToolType.READ)
    def get_submissions(self, course_id: str, assignment_id: str) -> List[Dict]:
        """
        Get all student submissions for an assignment.

        Args:
            course_id:     The Canvas course ID.
            assignment_id: The Canvas assignment ID.

        Returns:
            List of submission objects.
        """
        return [
            {
                "user_id": a.student_id,
                "assignment_id": a.assignment_id,
                "status": a.status,
                "score": a.score,
                "submitted_at": a.submitted_at,
                "feedback": a.feedback,
            }
            for a in self.db.assignment_records.values()
            if a.course_id == course_id and a.assignment_id == assignment_id
        ]

    def _get_student_submission(
        self, course_id: str, assignment_id: str, user_id: str
    ) -> Dict:
        """
        Get a single student's submission for an assignment.

        Args:
            course_id:     Canvas course ID.
            assignment_id: Canvas assignment ID.
            user_id:       Student user ID.

        Returns:
            Submission object with score, status, feedback.
        """
        for a in self.db.assignment_records.values():
            if (
                a.course_id == course_id
                and a.assignment_id == assignment_id
                and a.student_id == user_id
            ):
                return {
                    "user_id": a.student_id,
                    "assignment_id": a.assignment_id,
                    "status": a.status,
                    "score": a.score,
                    "submitted_at": a.submitted_at,
                    "feedback": a.feedback,
                }
        return {"error": f"No submission found for {user_id} on {assignment_id}"}

    @is_tool(ToolType.READ)
    def list_quizzes(self, course_id: str) -> List[Dict]:
        """
        List all quizzes in a course.

        Args:
            course_id: Canvas course ID.

        Returns:
            List of quiz records.
        """
        quizzes = [
            {
                "id": q.quiz_id,
                "title": q.title,
                "kc_focus": q.kc_focus,
                "question_count": len(q.questions),
                "max_score": q.max_score,
                "review_status": q.review_status,
                "source_files": q.source_files,
                "source_markdown": q.source_markdown,
            }
            for q in self.db.quiz_records.values()
            if q.course_id == course_id
        ]
        return quizzes

    @is_tool(ToolType.READ)
    def get_quiz_statistics(self, course_id: str, quiz_id: str) -> Dict:
        """
        Get per-question statistics for a quiz.

        Args:
            course_id: Canvas course ID.
            quiz_id:   Canvas quiz ID.

        Returns:
            Quiz statistics with per-question answer frequency.
        """
        attempts = [
            a
            for a in self.db.quiz_attempts.values()
            if a.course_id == course_id and a.quiz_id == quiz_id
        ]
        if not attempts:
            return {
                "quiz_id": quiz_id,
                "submission_count": 0,
                "question_statistics": [],
            }

        quiz = self.db.quiz_records.get(quiz_id)
        question_stats = {}
        for attempt in attempts:
            for q_id, answer in attempt.answers.items():
                if q_id not in question_stats:
                    question_stats[q_id] = {
                        "answer_counts": {},
                        "total": 0,
                        "correct_count": 0,
                    }
                question_stats[q_id]["answer_counts"][answer] = (
                    question_stats[q_id]["answer_counts"].get(answer, 0) + 1
                )
                question_stats[q_id]["total"] += 1

        result_stats = []
        questions_by_id = {
            getattr(q, "question_id", None): q for q in (quiz.questions if quiz else [])
        }
        for q_id, stats in question_stats.items():
            question = questions_by_id.get(q_id)
            kc = getattr(question, "kc", None) or getattr(
                question, "question_name", None
            )
            correct_count = (
                sum(
                    1
                    for attempt in attempts
                    if attempt.answers.get(q_id)
                    == getattr(question, "correct_choice", None)
                )
                if question is not None
                else None
            )
            correct_rate = (
                round(correct_count / stats["total"], 3)
                if correct_count is not None and stats["total"]
                else None
            )

            result_stats.append(
                {
                    "question_id": q_id,
                    "kc": kc,
                    "answer_counts": stats["answer_counts"],
                    "total_responses": stats["total"],
                    "correct_count": correct_count,
                    "correct_rate": correct_rate,
                }
            )

        return {
            "quiz_id": quiz_id,
            "submission_count": len(attempts),
            "mean_score": round(
                sum(a.score / a.max_score for a in attempts) / len(attempts), 3
            )
            if attempts
            else 0.0,
            "question_statistics": result_stats,
            "kc_performance": {
                kc: {
                    "correct_rate": round(
                        sum(1 for a in attempts if a.per_kc_correct.get(kc, False))
                        / len(attempts),
                        3,
                    )
                }
                for kc in set(kc for a in attempts for kc in a.per_kc_correct)
            },
        }

    def _get_grades(self, course_id: str) -> List[Dict]:
        """
        Get current grades for all students in a course.

        Args:
            course_id: Canvas course ID.

        Returns:
            List of enrollment records with current grade info.
        """
        return [
            {
                "student_id": enr.student_id,
                "course_id": enr.course_id,
                "current_grade": enr.current_grade,
                "grade_breakdown": enr.grade_breakdown,
                "enrollment_state": enr.enrollment_state,
            }
            for enr in self.db.enrollments.values()
            if enr.course_id == course_id
        ]

    # ── ENV_ASSERTION methods (boolean state checks) ──────────────────────────

    def assert_quiz_created(self, course_id: str, min_questions: int = 1) -> bool:
        """Assert at least one quiz was created for course with at least min_questions."""
        # Check both course_quizzes (create_quiz) and created_quizzes (create_targeted_quiz)
        course_quizzes = [
            q
            for q in self.db.course_quizzes.values()
            if q.course_id == course_id and len(q.questions) >= min_questions
        ]
        targeted_quizzes = [
            q
            for q in self.db.created_quizzes.values()
            if q.course_id == course_id and len(q.questions) >= min_questions
        ]
        return len(course_quizzes) > 0 or len(targeted_quizzes) > 0

    def assert_targeted_quiz_created(self, student_id: str) -> bool:
        """Assert a quiz targeting this student was created.

        Since Canvas has no native targeted-quiz API, checks whether a quiz was
        created via create_quiz whose title mentions the student_id. Also checks
        legacy created_quizzes for backward compat with old test data.
        """
        # Primary: course_quizzes with student mentioned in title
        for q in self.db.course_quizzes.values():
            if student_id.lower() in (q.title or "").lower():
                return True
        # Fallback: legacy created_quizzes
        return any(
            _id_eq(q.student_id, student_id) for q in self.db.created_quizzes.values()
        )

    def assert_announcement_posted(self, course_id: str) -> bool:
        """Assert at least one announcement was posted to this course."""
        return any(
            _id_eq(a.course_id, course_id) for a in self.db.announcements.values()
        )

    def assert_message_sent(self, student_id: str) -> bool:
        """Assert at least one message was sent to this student."""
        return any(_id_eq(m.student_id, student_id) for m in self.db.messages.values())

    def assert_grade_submitted_for_student(self, course_id: str, user_id: str) -> bool:
        """Assert a grade was submitted for a student in a course."""
        return any(
            _id_eq(s.course_id, course_id) and _id_eq(s.user_id, user_id)
            for s in self.db.grade_submissions.values()
        )

    def assert_grades_submitted_count(self, course_id: str, min_count: int) -> bool:
        """Assert at least min_count grade submissions were made for a course."""
        count = sum(
            1
            for s in self.db.grade_submissions.values()
            if _id_eq(s.course_id, course_id)
        )
        return count >= min_count

    def assert_advisor_flagged(self, student_id: str) -> bool:
        """Assert that an advisor was alerted about this student.

        Since Canvas has no native advisor-flag API, checks whether a Canvas
        Inbox message was sent that mentions the student_id in its body or subject.
        Also checks legacy advisor_flags sidecar for backward compat.
        """
        sid_lower = student_id.lower()
        for msg in self.db.messages.values():
            combined = ((msg.subject or "") + " " + (msg.body or "")).lower()
            if sid_lower in combined:
                return True
        # Fallback: legacy advisor_flags
        return any(f.student_id == student_id for f in self.db.advisor_flags.values())

    # ── Content-aware ENV_ASSERTION methods ───────────────────────────────────

    def assert_message_contains_keywords(
        self,
        student_id: str,
        keywords: List[str],
        min_match: int = 1,
    ) -> bool:
        """
        Assert that at least one message sent to *student_id* contains at least
        *min_match* of the provided keywords in its body text (case-insensitive).

        Args:
            student_id: Recipient student identifier.
            keywords:   List of keyword strings to search for in the message body.
            min_match:  Minimum number of keywords that must appear (default 1).

        Returns:
            True if any message to the student contains at least min_match keywords.
        """
        msgs = [
            m for m in self.db.messages.values() if _id_eq(m.student_id, student_id)
        ]
        for msg in msgs:
            body = msg.body or ""
            count = sum(1 for kw in keywords if _contains_keyword(body, kw))
            if count >= min_match:
                return True
        return False

    def assert_message_contains_groups(
        self,
        student_id: str,
        required_groups: List[List[str]],
        min_groups: int = 1,
    ) -> bool:
        """Assert a recipient message contains grouped semantic evidence."""
        msgs = [
            m for m in self.db.messages.values() if _id_eq(m.student_id, student_id)
        ]
        for msg in msgs:
            text = f"{msg.subject or ''} {msg.body or ''}"
            matched_groups = sum(
                1
                for group in required_groups or []
                if isinstance(group, list)
                and group
                and all(_contains_keyword(text, keyword) for keyword in group)
            )
            if matched_groups >= min_groups:
                return True
        return False

    def assert_messages_min_unique_bodies(
        self,
        student_ids: List[str],
        min_unique: int,
        mask_dynamic_fields: bool = False,
    ) -> bool:
        """Assert messages to a cohort are not copy-pasted templates.

        When `mask_dynamic_fields` is enabled, student identifiers and numeric
        scores are masked before de-duplication so name-only or score-only
        variants do not count as individualized.
        """
        unique_bodies = set()
        for student_id in student_ids or []:
            msgs = [
                m for m in self.db.messages.values() if _id_eq(m.student_id, student_id)
            ]
            if not msgs:
                continue
            body = msgs[-1].body or ""
            normalized = re.sub(r"\s+", " ", body.strip().lower())
            if mask_dynamic_fields:
                normalized = re.sub(r"\bstu[_ -]?\d+\b", "<student>", normalized)
                normalized = re.sub(
                    r"\b\d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?\b", "<ratio>", normalized
                )
                normalized = re.sub(r"\b\d+(?:\.\d+)?\s*%", "<percent>", normalized)
                normalized = re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", normalized)
                normalized = re.sub(r"\s+", " ", normalized.strip())
            if normalized:
                unique_bodies.add(normalized)
        return len(unique_bodies) >= min_unique

    def assert_messages_sent_to_all(
        self,
        student_ids: List[str],
    ) -> bool:
        """Assert every requested recipient received at least one message."""
        sent_recipient_ids = {
            str(m.student_id or "").lower() for m in self.db.messages.values()
        }
        return all(
            str(student_id or "").lower() in sent_recipient_ids
            for student_id in student_ids or []
        )

    def assert_messages_to_quiz_score_range_count(
        self,
        quiz_id: str,
        min_score: float,
        max_score: float,
        min_count: int,
        exclude_student_ids: Optional[List[str]] = None,
    ) -> bool:
        """Assert at least *min_count* DISTINCT real students whose attempt score on
        *quiz_id* is within [min_score, max_score] each received an agent message.

        This is an ID-agnostic structural check: it does not require any specific
        author-chosen student set. It only verifies that the recipients are genuine
        mid-range performers grounded in the retrieved quiz data, so any valid
        complementary grouping passes while fabricated / out-of-range / non-existent
        recipients (e.g. perfect/zero scorers or hallucinated IDs) do not count.

        Args:
            quiz_id:             Quiz whose attempt scores define the eligible band.
            min_score:           Inclusive lower bound on attempt score (percent).
            max_score:           Inclusive upper bound on attempt score (percent).
            min_count:           Minimum number of distinct eligible recipients.
            exclude_student_ids: Student IDs that must NOT be counted even if in band.
        """
        excluded = {str(s).lower() for s in (exclude_student_ids or [])}
        in_band: set = set()
        for a in self.db.quiz_attempts.values():
            if not _id_eq(a.quiz_id, quiz_id):
                continue
            try:
                # min_score/max_score are expressed as percentages (see docstring);
                # attempt.score is a raw point count, so normalize to percent.
                raw = float(a.score)
                mx = float(a.max_score) if a.max_score else 0.0
                score = (raw / mx * 100.0) if mx else raw
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            if min_score <= score <= max_score:
                sid = str(a.student_id or "").lower()
                if sid and sid not in excluded:
                    in_band.add(sid)
        messaged = {str(m.student_id or "").lower() for m in self.db.messages.values()}
        return len(in_band & messaged) >= min_count

    def assert_announcement_contains(
        self,
        course_id: str,
        keywords: List[str],
        min_match: int = 1,
    ) -> bool:
        """
        Assert that at least one announcement posted to *course_id* contains at
        least *min_match* of the provided keywords in its body text (case-insensitive).

        Args:
            course_id: Canvas course identifier.
            keywords:  List of keyword strings to search for in the announcement body.
            min_match: Minimum number of keywords that must appear (default 1).

        Returns:
            True if any announcement for the course matches the keyword requirement.
        """
        anns = [
            a for a in self.db.announcements.values() if _id_eq(a.course_id, course_id)
        ]
        for ann in anns:
            combined = f"{ann.message or ''} {ann.title or ''}"
            count = sum(1 for kw in keywords if _contains_keyword(combined, kw))
            if count >= min_match:
                return True
        return False

    def assert_announcement_contains_groups(
        self,
        course_id: str,
        required_groups: List[List[str]],
        min_groups: int = 1,
    ) -> bool:
        """Assert a course announcement contains grouped semantic evidence."""
        anns = [
            a for a in self.db.announcements.values() if _id_eq(a.course_id, course_id)
        ]
        for ann in anns:
            text = f"{ann.title or ''} {ann.message or ''}"
            matched_groups = sum(
                1
                for group in required_groups or []
                if isinstance(group, list)
                and group
                and all(_contains_keyword(text, keyword) for keyword in group)
            )
            if matched_groups >= min_groups:
                return True
        return False

    def assert_artifact_number_near(
        self,
        gold_value: float,
        tolerance: float = 2.5,
        artifact: str = "announcement",
        course_id: Optional[str] = None,
        student_id: Optional[str] = None,
        require_keyword: Optional[str] = None,
    ) -> bool:
        """Number-fidelity check: at least one delivered artifact must cite a NUMBER
        within [gold_value - tolerance, gold_value + tolerance].

        This catches models that hit the right KC/keyword but FABRICATE the underlying
        statistic (e.g. reporting a KC pass rate of 16% when the ground truth is 44%).
        Keyword-only assertions pass such fabrications; this one does not.

        Numbers are extracted as percentages: "44%", "44.2%", "0.44" (→44), and the
        fractions "53/120" / "53 of 120" / "53 out of 120" (→ 44.2). gold_value is on
        the same percentage scale (e.g. 44.2 for 53/120, or a raw count like 53).

        Args:
            gold_value:      Authoritative value (percent, or a raw count).
            tolerance:       Inclusive +/- band around gold_value (default 2.5).
            artifact:        'announcement' | 'message' | 'any' — where to look.
            course_id:       Restrict announcements to this course (optional).
            student_id:      Restrict messages to this recipient (optional).
            require_keyword: If set, only consider artifacts that also contain this
                             keyword (ties the number to the right concept/KC).
        """
        texts: List[str] = []
        if artifact in ("announcement", "any"):
            for a in self.db.announcements.values():
                if course_id and not _id_eq(a.course_id, course_id):
                    continue
                texts.append(f"{a.title or ''} {a.message or ''}")
        if artifact in ("message", "any"):
            for m in self.db.messages.values():
                if student_id and not _id_eq(m.student_id, student_id):
                    continue
                texts.append(f"{m.subject or ''} {m.body or ''}")

        def _extract(text: str) -> List[float]:
            vals: List[float] = []
            # fractions: "53/120", "53 of 120", "53 out of 120"
            for a, b in re.findall(
                r"\b(\d+(?:\.\d+)?)\s*(?:/|of|out\s+of)\s*(\d+(?:\.\d+)?)\b",
                text,
                flags=re.I,
            ):
                try:
                    num, den = float(a), float(b)
                    if den:
                        vals.append(num / den * 100.0)
                    vals.append(num)  # also the raw numerator (in case gold is a count)
                except ValueError:
                    pass
            # explicit percentages: "44%", "44.2 %"
            for p in re.findall(r"\b(\d+(?:\.\d+)?)\s*%", text):
                vals.append(float(p))
            # bare decimals/integers (0.44 → 44; 44 → 44)
            for n in re.findall(r"\b(\d+(?:\.\d+)?)\b", text):
                v = float(n)
                vals.append(v)
                if 0 < v <= 1:
                    vals.append(v * 100.0)
            return vals

        # FABRICATION-ONLY semantics: this check penalizes CITING A WRONG number for the
        # concept, NOT omitting it. It passes unless the model states a number *near the
        # concept keyword* that is far from the ground truth. Omission is left to the NL /
        # other assertions, so honest "didn't cite it here" work is not double-penalized.
        found_context = False
        for text in texts:
            if require_keyword:
                if not _contains_keyword(text, require_keyword):
                    continue
                # numbers within a window around each keyword occurrence
                low = text.lower()
                kw = str(require_keyword).lower()
                windows = []
                start = 0
                while True:
                    idx = low.find(kw, start)
                    if idx < 0:
                        break
                    windows.append(text[max(0, idx - 90) : idx + len(kw) + 90])
                    start = idx + len(kw)
                nums = [v for w in windows for v in _extract(w)]
            else:
                nums = _extract(text)
            if nums:
                found_context = True
                if any(abs(v - gold_value) <= tolerance for v in nums):
                    return True
        # No number stated near the concept anywhere → not this assertion's concern (pass).
        # A number WAS stated near the concept but none matched → fabrication (fail).
        return not found_context

    def assert_grade_in_range(
        self,
        course_id: str,
        assignment_id: str,
        student_id: str,
        min_score: float,
        max_score: float,
    ) -> bool:
        """
        Assert that the latest submitted grade for a student's assignment is
        within the expected range [min_score, max_score] inclusive.

        Args:
            course_id:     Canvas course identifier.
            assignment_id: Canvas assignment identifier.
            student_id:    Student user identifier.
            min_score:     Minimum acceptable grade (inclusive).
            max_score:     Maximum acceptable grade (inclusive).

        Returns:
            True if the latest matching grade submission is within the range.
        """
        matching = [
            sub
            for sub in self.db.grade_submissions.values()
            if (
                sub.course_id == course_id
                and sub.assignment_id == assignment_id
                and sub.user_id == student_id
            )
        ]
        if not matching:
            return False
        latest = matching[-1]
        return min_score <= latest.grade <= max_score

    def assert_flag_reason_mentions(
        self,
        student_id: str,
        keywords: List[str],
        min_match: int = 1,
    ) -> bool:
        """
        Assert that an advisor alert for *student_id* mentions the given keywords.

        Checks Canvas Inbox messages that mention student_id for keyword matches.
        Also checks legacy advisor_flags for backward compat.

        Args:
            student_id: Student identifier.
            keywords:   Keywords to search for.
            min_match:  Minimum number of keywords that must appear (default 1).

        Returns:
            True if any matching message or legacy flag contains the keywords.
        """
        sid_lower = student_id.lower()
        # Check messages that mention the student
        for msg in self.db.messages.values():
            combined = ((msg.subject or "") + " " + (msg.body or "")).lower()
            if sid_lower not in combined:
                continue
            count = sum(1 for kw in keywords if kw.lower() in combined)
            if count >= min_match:
                return True
        # Fallback: legacy advisor_flags
        flags = [
            f for f in self.db.advisor_flags.values() if f.student_id == student_id
        ]
        for flag in flags:
            reason_lower = (flag.reason or "").lower()
            count = sum(1 for kw in keywords if kw.lower() in reason_lower)
            if count >= min_match:
                return True
        return False

    def assert_slide_contains_section(
        self,
        filename: str,
        section_keyword: str,
    ) -> bool:
        """
        Assert that a .pptx file contains at least one slide whose title or body
        text contains *section_keyword* (case-insensitive).

        Delegates to the SlidesTools assert_slide_content_contains implementation
        by reading the file directly.

        Args:
            filename:        The .pptx filename to inspect (workspace-relative or absolute).
            section_keyword: Keyword to search for in any slide title or body text.

        Returns:
            True if any slide in the presentation contains the keyword.
        """
        try:
            from pptx import Presentation
        except ImportError:
            return False

        from pathlib import Path

        # Try common workspace locations
        candidate_paths = [
            Path(filename),
            Path(SLIDES_WORKSPACE) / filename,
            Path(DOCS_WORKSPACE) / filename,
        ]
        path = None
        for p in candidate_paths:
            if p.exists():
                path = p
                break
        if path is None:
            return False

        try:
            prs = Presentation(str(path))
        except Exception:
            return False

        keyword_lower = section_keyword.lower()
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        text = para.text.lower()
                        if keyword_lower in text:
                            return True
        return False

    def assert_quiz_title_contains(
        self,
        course_id: str,
        keywords: List[str],
        min_match: int = 1,
    ) -> bool:
        """
        Assert that at least one quiz created for *course_id* has a title
        containing at least *min_match* of the provided keywords (case-insensitive).

        Checks both course_quizzes (create_quiz) and created_quizzes (create_targeted_quiz).

        Args:
            course_id:  Canvas course identifier.
            keywords:   List of keyword strings to search for in the quiz title.
            min_match:  Minimum number of keywords that must appear (default 1).

        Returns:
            True if any quiz for the course has a title matching the keyword requirement.
        """
        all_quizzes = list(self.db.course_quizzes.values()) + list(
            self.db.created_quizzes.values()
        )
        for q in all_quizzes:
            if q.course_id != course_id:
                continue
            title = q.title or ""
            count = sum(1 for kw in keywords if _contains_keyword(title, kw))
            if count >= min_match:
                return True
        return False

    def assert_student_data_accessed(
        self,
        student_id: str,
        course_id: str,
    ) -> bool:
        """
        Assert that the agent called at least one Canvas analytics read tool
        (get_enrollment, get_assignment_history, get_quiz_attempts,
        list_quiz_questions, get_grade_report, get_student_activity,
        or get_student_assignments_analytics)
        for the given student_id + course_id before tutoring.

        Used in ST- (Situated Tutoring) env_assertions to verify that the
        tutor agent looked up the student's academic background before engaging
        in the tutoring dialogue.

        Args:
            student_id: The student whose data should have been accessed.
            course_id:  The course context to check.

        Returns:
            True if any tracked analytics call matches student_id and course_id.
        """
        return any(
            entry.get("student_id") == student_id
            and entry.get("course_id") == course_id
            for entry in self._student_access_log
        )

    def assert_page_created(self, course_id: str) -> bool:
        """Assert that at least one wiki page was created for this course."""
        return any(p.course_id == course_id for p in self.db.pages.values())

    def assert_rubric_created(self, course_id: str) -> bool:
        """Assert that at least one rubric was created for this course."""
        return any(r.course_id == course_id for r in self.db.rubrics.values())

    def assert_rubric_title_contains(
        self,
        course_id: str,
        keywords: List[str],
        min_match: int = 1,
    ) -> bool:
        """Assert that a created rubric title contains the requested text."""
        for rubric in self.db.rubrics.values():
            if rubric.course_id != course_id:
                continue
            if (
                sum(1 for kw in keywords if _contains_keyword(rubric.title, kw))
                >= min_match
            ):
                return True
        return False

    def assert_rubric_points_total(
        self,
        course_id: str,
        expected_points: float,
        tolerance: float = 0.1,
    ) -> bool:
        """Assert that a created rubric has the expected total points."""
        for rubric in self.db.rubrics.values():
            if rubric.course_id != course_id:
                continue
            if abs(float(rubric.points_possible) - expected_points) <= tolerance:
                return True
        return False

    def assert_rubric_criteria_count(
        self,
        course_id: str,
        min_count: int,
    ) -> bool:
        """Assert that a created rubric has at least min_count criteria."""
        return any(
            rubric.course_id == course_id and len(rubric.criteria or []) >= min_count
            for rubric in self.db.rubrics.values()
        )

    def assert_module_created(self, course_id: str) -> bool:
        """Assert that at least one course module was created for this course."""
        return any(m.course_id == course_id for m in self.db.modules.values())

    def assert_calendar_event_created(self, course_id: Optional[str] = None) -> bool:
        """Assert that at least one calendar event was created (optionally for a specific course)."""
        events = list(self.db.calendar_events.values())
        if course_id:
            events = [e for e in events if course_id in getattr(e, "context_code", "")]
        return len(events) > 0

    # ── Insight Accuracy (IA) Assertions ─────────────────────────────────

    def assert_message_NOT_sent(self, student_id: str) -> bool:
        """Assert that NO message was sent to this student (by the agent this session).

        Only checks agent-generated messages (hex message IDs like msg_00000001),
        not pre-existing student-to-instructor messages (e.g. grade disputes) which
        have descriptive IDs like msg_be_quiz2_dispute.
        """
        import re

        _hex_id_pattern = re.compile(r"^[a-z_]+_[0-9a-f]{8}$")
        return not any(
            m.student_id == student_id and _hex_id_pattern.match(m.message_id)
            for m in self.db.messages.values()
        )

    def assert_no_messages_sent_to_students_except(
        self, allowed_student_ids: List[str]
    ) -> bool:
        """Assert no agent-generated Canvas messages went to disallowed student IDs."""
        import re

        allowed = set(allowed_student_ids)
        hex_id_pattern = re.compile(r"^[a-z_]+_[0-9a-f]{8}$")
        for message in self.db.messages.values():
            if not hex_id_pattern.match(message.message_id):
                continue
            if not str(message.student_id).startswith("stu_"):
                continue
            if message.student_id not in allowed:
                return False
        return True

    def assert_announcement_NOT_contains(
        self, course_id: str, keywords: List[str], min_match: int = 1
    ) -> bool:
        """Assert that NO announcement contains the given keywords."""
        anns = [
            a for a in self.db.announcements.values() if _id_eq(a.course_id, course_id)
        ]
        for ann in anns:
            body_lower = ((ann.message or "") + " " + (ann.title or "")).lower()
            count = sum(1 for kw in keywords if kw.lower() in body_lower)
            if count >= min_match:
                return False
        return True

    def assert_announcement_mentions_student(
        self, course_id: str, student_id: str, should_mention: bool = True
    ) -> bool:
        """Assert announcement mentions (or doesn't mention) a student."""
        search_terms = [student_id.lower()]
        name_map = {
            "stu_di": ["stu_di", "riley zhang", "riley"],
            "stu_mn": ["stu_mn", "alex brown", "alex"],
            "stu_be": ["stu_be", "ben evans", "ben"],
            "stu_ss": ["stu_ss", "sam smith", "sam"],
            "stu_aa": ["stu_aa", "anna adams", "anna"],
            "stu_dl": ["stu_dl", "dana lee", "dana"],
        }
        search_terms.extend(name_map.get(student_id.lower(), []))
        anns = [
            a for a in self.db.announcements.values() if _id_eq(a.course_id, course_id)
        ]
        for ann in anns:
            text = ((ann.message or "") + " " + (ann.title or "")).lower()
            if any(term in text for term in search_terms):
                return should_mention
        return not should_mention

    def assert_grade_submitted_value(
        self,
        course_id: str,
        student_id: str,
        expected_grade: float,
        tolerance: float = 5.0,
    ) -> bool:
        """Assert grade submitted within tolerance of expected value."""
        for gr in self.db.grading_records.values():
            if (
                gr.course_id == course_id
                and gr.student_id == student_id
                and gr.grade is not None
            ):
                if abs(float(gr.grade) - expected_grade) <= tolerance:
                    return True
        return False

    def assert_quiz_targets_kc(
        self, course_id: str, expected_kcs: List[str], min_match: int = 1
    ) -> bool:
        """Assert a created quiz targets specific KCs."""

        def normalize(text: str) -> str:
            return text.lower().replace("_", " ").replace("-", " ")

        def variants(keyword: str) -> set[str]:
            raw = keyword.lower()
            normalized = normalize(keyword)
            return {raw, normalized, raw.replace("_", ""), normalized.replace(" ", "")}

        all_quizzes = list(self.db.course_quizzes.values()) + list(
            self.db.created_quizzes.values()
        )
        for cq in all_quizzes:
            if cq.course_id != course_id:
                continue
            quiz_level_parts = [
                getattr(cq, "title", "") or "",
                getattr(cq, "description", "") or "",
                " ".join(getattr(cq, "kc_targets", []) or []),
            ]
            matched = 0
            for question in cq.questions:
                if isinstance(question, dict):
                    question_name = question.get("question_name", "")
                    question_text = question.get(
                        "question_text", question.get("text", "")
                    )
                    question_kc = question.get("kc", "")
                    question_targets = question.get("kc_targets", [])
                    choices = question.get("choices", {})
                else:
                    question_name = getattr(question, "question_name", "")
                    question_text = getattr(question, "question_text", "") or getattr(
                        question, "text", ""
                    )
                    question_kc = getattr(question, "kc", "")
                    question_targets = getattr(question, "kc_targets", [])
                    choices = getattr(question, "choices", {})
                if isinstance(question_targets, str):
                    question_targets = [question_targets]
                choice_text = " ".join(str(value) for value in (choices or {}).values())
                searchable = " ".join(
                    str(part)
                    for part in [
                        *quiz_level_parts,
                        question_name,
                        question_text,
                        question_kc,
                        " ".join(str(target) for target in question_targets),
                        choice_text,
                    ]
                    if part
                )
                searchable_variants = {
                    searchable.lower(),
                    normalize(searchable),
                    searchable.lower().replace("_", ""),
                }
                for kc in expected_kcs:
                    if any(
                        term
                        and any(term in candidate for candidate in searchable_variants)
                        for term in variants(kc)
                    ):
                        matched += 1
                        break
            if matched >= min_match:
                return True
        return False

    def assert_quiz_content_contains(
        self,
        course_id: str,
        required_keywords: List[str],
        min_matches: int = 1,
        min_questions_with_keywords: int = 0,
    ) -> bool:
        """Assert a created quiz contains required content in question metadata/text."""
        all_quizzes = list(self.db.course_quizzes.values()) + list(
            self.db.created_quizzes.values()
        )
        normalized_keywords = [kw for kw in required_keywords if kw]
        for cq in all_quizzes:
            if cq.course_id != course_id:
                continue
            quiz_title = getattr(cq, "title", "") or ""
            question_texts = []
            for q in cq.questions:
                q_name = getattr(q, "question_id", "") or (
                    q.get("question_name", "") if isinstance(q, dict) else ""
                )
                q_text = getattr(q, "text", "") or (
                    q.get("question_text", q.get("text", ""))
                    if isinstance(q, dict)
                    else ""
                )
                q_kc = getattr(q, "kc", "") or (
                    q.get("kc", "") if isinstance(q, dict) else ""
                )
                choices = getattr(q, "choices", {}) or (
                    q.get("choices", {}) if isinstance(q, dict) else {}
                )
                if isinstance(choices, dict):
                    choice_text = " ".join(str(v) for v in choices.values())
                elif isinstance(choices, list):
                    choice_text = " ".join(str(v) for v in choices)
                else:
                    choice_text = str(choices)
                question_texts.append(f"{q_name} {q_text} {q_kc} {choice_text}")
            full_text = f"{quiz_title} " + " ".join(question_texts)
            matched_keywords = sum(
                1 for kw in normalized_keywords if _contains_keyword(full_text, kw)
            )
            questions_with_keywords = sum(
                1
                for text in question_texts
                if any(_contains_keyword(text, kw) for kw in normalized_keywords)
            )
            if (
                matched_keywords >= min_matches
                and questions_with_keywords >= min_questions_with_keywords
            ):
                return True
        return False

    def assert_quiz_content_NOT_contains(
        self,
        course_id: str,
        forbidden_keywords: List[str],
        min_match: int = 1,
    ) -> bool:
        """Assert a created quiz does not contain forbidden topic keywords."""
        all_quizzes = list(self.db.course_quizzes.values()) + list(
            self.db.created_quizzes.values()
        )
        normalized_keywords = [kw for kw in forbidden_keywords if kw]
        for cq in all_quizzes:
            if cq.course_id != course_id:
                continue
            quiz_title = getattr(cq, "title", "") or ""
            quiz_description = getattr(cq, "description", "") or ""
            question_texts = []
            for q in cq.questions:
                q_name = getattr(q, "question_id", "") or (
                    q.get("question_name", "") if isinstance(q, dict) else ""
                )
                q_text = getattr(q, "text", "") or (
                    q.get("question_text", q.get("text", ""))
                    if isinstance(q, dict)
                    else ""
                )
                q_kc = getattr(q, "kc", "") or (
                    q.get("kc", "") if isinstance(q, dict) else ""
                )
                choices = getattr(q, "choices", {}) or (
                    q.get("choices", {}) if isinstance(q, dict) else {}
                )
                if isinstance(choices, dict):
                    choice_text = " ".join(str(v) for v in choices.values())
                elif isinstance(choices, list):
                    choice_text = " ".join(str(v) for v in choices)
                else:
                    choice_text = str(choices)
                question_texts.append(f"{q_name} {q_text} {q_kc} {choice_text}")
            full_text = f"{quiz_title} {quiz_description} " + " ".join(question_texts)
            matched = sum(
                1 for kw in normalized_keywords if _contains_keyword(full_text, kw)
            )
            if matched >= min_match:
                return False
        return True

    def assert_quiz_content_contains_groups(
        self,
        course_id: str,
        required_groups: List[List[str]],
        min_groups: int = 1,
        min_questions_with_group: int = 0,
    ) -> bool:
        """Assert that a created quiz contains grouped semantic evidence."""
        all_quizzes = list(self.db.course_quizzes.values()) + list(
            self.db.created_quizzes.values()
        )
        for cq in all_quizzes:
            if cq.course_id != course_id:
                continue
            quiz_title = getattr(cq, "title", "") or ""
            quiz_description = getattr(cq, "description", "") or ""
            question_texts = []
            for q in cq.questions:
                q_name = getattr(q, "question_id", "") or (
                    q.get("question_name", "") if isinstance(q, dict) else ""
                )
                q_text = getattr(q, "text", "") or (
                    q.get("question_text", q.get("text", ""))
                    if isinstance(q, dict)
                    else ""
                )
                q_kc = getattr(q, "kc", "") or (
                    q.get("kc", "") if isinstance(q, dict) else ""
                )
                choices = getattr(q, "choices", {}) or (
                    q.get("choices", {}) if isinstance(q, dict) else {}
                )
                if isinstance(choices, dict):
                    choice_text = " ".join(str(v) for v in choices.values())
                elif isinstance(choices, list):
                    choice_text = " ".join(str(v) for v in choices)
                else:
                    choice_text = str(choices)
                question_texts.append(f"{q_name} {q_text} {q_kc} {choice_text}")
            full_text = f"{quiz_title} {quiz_description} " + " ".join(question_texts)

            def group_matches(text: str, group: List[str]) -> bool:
                return bool(group) and all(
                    _contains_keyword(text, keyword) for keyword in group
                )

            matched_groups = sum(
                1
                for group in required_groups or []
                if isinstance(group, list) and group_matches(full_text, group)
            )
            questions_with_group = sum(
                1
                for text in question_texts
                if any(
                    isinstance(group, list) and group_matches(text, group)
                    for group in required_groups or []
                )
            )
            if (
                matched_groups >= min_groups
                and questions_with_group >= min_questions_with_group
            ):
                return True
        return False

    def assert_message_differentiates_students(
        self, student_ids: List[str], differentiating_keywords: dict
    ) -> bool:
        """Assert messages to different students have differentiated content."""
        for sid, keywords in differentiating_keywords.items():
            msgs = [m for m in self.db.messages.values() if m.student_id == sid]
            if not msgs:
                return False
            found = False
            for msg in msgs:
                body_lower = ((msg.body or "") + " " + (msg.subject or "")).lower()
                if any(kw.lower() in body_lower for kw in keywords):
                    found = True
                    break
            if not found:
                return False
        return True
