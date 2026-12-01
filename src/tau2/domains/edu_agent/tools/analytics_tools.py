"""
Learning Analytics Tools — class-level aggregation and risk scoring.

Extends the single-student tools from canvas_tutoring with class-wide
analysis capabilities needed for the LA (Learning Analytics) benchmark phase.

Tools in this module aggregate the loaded mock LMS fixture (quiz submissions,
enrollments, attendance, and grades). In HTTP mode, CanvasHTTPTools provides
the matching analytics endpoint instead.

Tools that do NOT correspond to any real Canvas API endpoint have been
removed as agent-facing tools:
  - get_class_kc_mastery (not a Canvas concept; agents derive KC gaps
    from list_quiz_questions + get_quiz_statistics + get_quiz_submissions)
  - compute_class_learning_gain (post-processing; compute manually from
    two get_quiz_submissions calls)
"""

from typing import Dict, List

from tau2.domains.canvas_tutoring.data_model import CanvasDB
from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool


class AnalyticsTools(ToolKitBase):
    """
    Class-level learning analytics tools.

    Requires a CanvasDB (same mock DB used by canvas_tutoring).
    These tools scan all students in a course, not just one.
    """

    def __init__(self, db: CanvasDB):
        super().__init__(db)

    @is_tool(ToolType.READ)
    def get_student_analytics(self, course_id: str) -> List[Dict]:
        """
        Return per-student analytics for all enrolled students in a course.

        This is a mock-mode convenience wrapper that matches the policy and
        CanvasHTTPTools API.  It is computed from enrollments, assignment
        records, and quiz attempts already present in the mock Canvas DB.
        """
        rows = []
        for enr in self.db.enrollments.values():
            if enr.course_id != course_id:
                continue
            student = self.db.students.get(enr.student_id)
            attendance_total = len(enr.attendance)
            attendance_present = sum(
                1 for a in enr.attendance if a.status in ("present", "late")
            )
            stored_attendance_rate = getattr(enr, "attendance_rate", None)
            assignment_records = [
                a
                for a in self.db.assignment_records.values()
                if a.student_id == enr.student_id and a.course_id == course_id
            ]
            assignment_total = len(assignment_records)
            assignment_submitted = sum(
                1
                for a in assignment_records
                if a.status in ("submitted", "graded", "excused")
            )
            quiz_attempts = [
                a
                for a in self.db.quiz_attempts.values()
                if a.student_id == enr.student_id and a.course_id == course_id
            ]
            weak_kcs = []
            for attempt in quiz_attempts:
                for kc, correct in attempt.per_kc_correct.items():
                    if not correct:
                        weak_kcs.append(kc)
            rows.append(
                {
                    "student_id": enr.student_id,
                    "student_name": student.name if student else enr.student_id,
                    "course_id": course_id,
                    "current_grade": enr.current_grade,
                    "attendance_rate": (
                        round(stored_attendance_rate, 3)
                        if stored_attendance_rate is not None
                        else round(attendance_present / attendance_total, 3)
                        if attendance_total
                        else None
                    ),
                    "submission_rate": round(assignment_submitted / assignment_total, 3)
                    if assignment_total
                    else None,
                    "avg_quiz_pct": round(
                        sum(a.score / a.max_score for a in quiz_attempts)
                        / len(quiz_attempts),
                        3,
                    )
                    if quiz_attempts
                    else None,
                    "weak_kcs": sorted(set(weak_kcs)),
                }
            )
        return rows

    # NOTE: get_class_risk_report is NOT exposed as an agent-callable @is_tool.
    # Canvas LMS has no native risk-scoring / "class risk report" endpoint (same
    # reason get_at_risk_summary was removed). Agents must derive at-risk students
    # from real Canvas data (get_student_analytics + get_quiz_submissions +
    # get_grade_report). The private _get_class_risk_report below remains for
    # internal/eval use only.
    def get_class_risk_report(
        self,
        course_id: str,
        include_low_risk: bool = False,
    ) -> List[Dict]:
        """Internal-only (not an agent tool): see _get_class_risk_report."""
        return self._get_class_risk_report(
            course_id=course_id,
            include_low_risk=include_low_risk,
        )

    @is_tool(ToolType.READ)
    def get_quiz_attempts(self, student_id: str, course_id: str) -> List[Dict]:
        """
        Return quiz attempts for one student in one course.
        """
        return [
            a.model_dump()
            for a in self.db.quiz_attempts.values()
            if a.student_id == student_id and a.course_id == course_id
        ]

    @is_tool(ToolType.READ)
    def get_grade_report(self, student_id: str, course_id: str) -> Dict:
        """
        Return a compact grade and assignment-completion report for a student.
        """
        enrollment = next(
            (
                e
                for e in self.db.enrollments.values()
                if e.student_id == student_id and e.course_id == course_id
            ),
            None,
        )
        assignment_records = [
            a.model_dump()
            for a in self.db.assignment_records.values()
            if a.student_id == student_id and a.course_id == course_id
        ]
        return {
            "student_id": student_id,
            "course_id": course_id,
            "current_grade": enrollment.current_grade if enrollment else None,
            "assignment_records": assignment_records,
        }

    @is_tool(ToolType.READ)
    def get_assignment_history(self, student_id: str, course_id: str) -> List[Dict]:
        """
        Return assignment records for one student in one course.
        """
        return [
            a.model_dump()
            for a in self.db.assignment_records.values()
            if a.student_id == student_id and a.course_id == course_id
        ]

    def _compute_kc_mastery(self, course_id: str) -> Dict:
        """
        Internal helper: compute KC mastery from per_kc_correct fields in quiz_attempts.

        NOT exposed as an agent tool — Canvas LMS has no KC mastery endpoint.
        Agents derive KC performance by calling list_quiz_questions (to get KC tags
        per question) combined with get_quiz_submissions / get_quiz_statistics.
        This method is used only by the evaluator internals.

        Args:
            course_id: The course identifier.

        Returns:
            Dict mapping KC → {
              'students_assessed': int,
              'class_mastery': float,     # 0.0–1.0
              'struggling_students': list # student_ids with mastery < 0.6
            }
        """
        # Collect all enrolled students
        enrolled_ids = [
            enr.student_id
            for enr in self.db.enrollments.values()
            if enr.course_id == course_id
        ]

        kc_data: Dict[str, Dict] = {}
        for student_id in enrolled_ids:
            attempts = [
                a
                for a in self.db.quiz_attempts.values()
                if a.student_id == student_id and a.course_id == course_id
            ]
            per_student: Dict[str, Dict] = {}
            for attempt in attempts:
                for kc, correct in attempt.per_kc_correct.items():
                    if kc not in per_student:
                        per_student[kc] = {"attempts": 0, "correct": 0}
                    per_student[kc]["attempts"] += 1
                    if correct:
                        per_student[kc]["correct"] += 1

            for kc, data in per_student.items():
                mastery = (
                    data["correct"] / data["attempts"] if data["attempts"] else 0.0
                )
                if kc not in kc_data:
                    kc_data[kc] = {
                        "students_assessed": 0,
                        "total_mastery": 0.0,
                        "struggling_students": [],
                    }
                kc_data[kc]["students_assessed"] += 1
                kc_data[kc]["total_mastery"] += mastery
                if mastery < 0.6:
                    kc_data[kc]["struggling_students"].append(student_id)

        # Compute averages
        result = {}
        for kc, data in kc_data.items():
            n = data["students_assessed"]
            result[kc] = {
                "students_assessed": n,
                "class_mastery": round(data["total_mastery"] / n, 3) if n else 0.0,
                "struggling_students": data["struggling_students"],
            }
        return result

    def _get_class_risk_report(
        self,
        course_id: str,
        include_low_risk: bool = False,
    ) -> List[Dict]:
        """
        Generate a ranked at-risk student report for an entire course.

        Scans all enrolled students, computes risk scores, and returns a list
        sorted by risk level (high → medium → low) with supporting evidence.

        Args:
            course_id:        The course identifier.
            include_low_risk: If True, include low-risk students in the output.
                              Default False (only medium + high risk returned).

        Returns:
            List of risk dicts sorted by severity:
            {'student_id', 'student_name', 'risk_level', 'attendance_rate',
             'submission_rate', 'avg_quiz_pct', 'current_grade', 'overdue_count'}
        """
        enrolled = [
            enr for enr in self.db.enrollments.values() if enr.course_id == course_id
        ]

        risk_order = {"high": 0, "medium": 1, "low": 2}
        reports = []
        for enr in enrolled:
            student_id = enr.student_id
            student = self.db.students.get(student_id)
            name = student.name if student else student_id

            total = len(enr.attendance)
            present = sum(1 for a in enr.attendance if a.status in ("present", "late"))
            stored_attendance_rate = getattr(enr, "attendance_rate", None)
            att_rate = (
                round(stored_attendance_rate, 3)
                if stored_attendance_rate is not None
                else round(present / total, 3)
                if total
                else None
            )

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
            sub_rate = round(submitted / total_asgn, 3) if total_asgn else None

            attempts = [
                a
                for a in self.db.quiz_attempts.values()
                if a.student_id == student_id and a.course_id == course_id
            ]
            avg_quiz_pct = (
                round(sum(a.score / a.max_score for a in attempts) / len(attempts), 3)
                if attempts
                else None
            )

            # Risk heuristic (same as CanvasTools.get_at_risk_summary)
            risk_score = 0
            if att_rate is not None:
                risk_score += 2 if att_rate < 0.5 else (1 if att_rate < 0.7 else 0)
            if sub_rate is not None:
                risk_score += 2 if sub_rate < 0.5 else (1 if sub_rate < 0.7 else 0)
            if avg_quiz_pct is not None:
                risk_score += (
                    2 if avg_quiz_pct < 0.4 else (1 if avg_quiz_pct < 0.6 else 0)
                )
            if enr.current_grade is not None:
                risk_score += (
                    2
                    if enr.current_grade < 50
                    else (1 if enr.current_grade < 65 else 0)
                )

            risk_level = (
                "high" if risk_score >= 5 else "medium" if risk_score >= 2 else "low"
            )

            if risk_level == "low" and not include_low_risk:
                continue

            reports.append(
                {
                    "student_id": student_id,
                    "student_name": name,
                    "risk_level": risk_level,
                    "risk_score": risk_score,
                    "attendance_rate": att_rate,
                    "submission_rate": sub_rate,
                    "avg_quiz_pct": avg_quiz_pct,
                    "current_grade": enr.current_grade,
                    "overdue_count": overdue,
                }
            )

        return sorted(
            reports, key=lambda r: (risk_order[r["risk_level"]], -r["risk_score"])
        )

    def _compute_class_learning_gain(
        self,
        course_id: str,
        pre_quiz_id: str,
        post_quiz_id: str,
    ) -> Dict:
        """
        Internal helper: compute Hake's normalised learning gain for the whole class.

        NOT exposed as an agent tool — Canvas LMS has no learning-gain endpoint.
        Agents can manually compute this from two get_quiz_submissions calls.

        g = (post_score - pre_score) / (max_score - pre_score)

        Only includes students who attempted BOTH quizzes.

        Args:
            course_id:    The course identifier.
            pre_quiz_id:  Quiz ID used as the pre-test.
            post_quiz_id: Quiz ID used as the post-test.

        Returns:
            Dict with 'n_students' (int), 'mean_pre_pct' (float),
            'mean_post_pct' (float), 'mean_hake_gain' (float),
            'per_student' (list of per-student gains).
        """
        enrolled_ids = {
            enr.student_id
            for enr in self.db.enrollments.values()
            if enr.course_id == course_id
        }

        pre_by_student: Dict[str, float] = {}
        post_by_student: Dict[str, float] = {}

        for attempt in self.db.quiz_attempts.values():
            if attempt.student_id not in enrolled_ids:
                continue
            pct = attempt.score / attempt.max_score if attempt.max_score else 0.0
            if attempt.quiz_id == pre_quiz_id:
                pre_by_student[attempt.student_id] = pct
            elif attempt.quiz_id == post_quiz_id:
                post_by_student[attempt.student_id] = pct

        both = set(pre_by_student) & set(post_by_student)
        per_student = []
        for sid in both:
            pre = pre_by_student[sid]
            post = post_by_student[sid]
            gain = (post - pre) / (1.0 - pre) if pre < 1.0 else 1.0
            per_student.append(
                {
                    "student_id": sid,
                    "pre_pct": round(pre, 3),
                    "post_pct": round(post, 3),
                    "hake_gain": round(gain, 3),
                }
            )

        n = len(per_student)
        return {
            "n_students": n,
            "mean_pre_pct": round(sum(s["pre_pct"] for s in per_student) / n, 3)
            if n
            else 0.0,
            "mean_post_pct": round(sum(s["post_pct"] for s in per_student) / n, 3)
            if n
            else 0.0,
            "mean_hake_gain": round(sum(s["hake_gain"] for s in per_student) / n, 3)
            if n
            else 0.0,
            "per_student": per_student,
        }
