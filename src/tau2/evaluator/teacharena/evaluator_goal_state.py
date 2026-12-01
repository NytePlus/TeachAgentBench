# Adapted from CinderD/TeachArena d9a673dc (CC BY 4.0); see NOTICE.md.
"""
Goal State Evaluator — τ-bench style DB state comparison.

Compares the actual DB write-state after task execution against
the expected goal state defined in task.evaluation_criteria.expected_goal_state.

This is the most deterministic verification layer — purely programmatic,
no LLM judge, directly checks "did the right things get written to the DB?"

Expected goal state format:
{
    "messages": [
        {"to": "stu_di", "contains": ["chain_rule", "attendance"]},
        {"to": "stu_mn", "contains": ["practice"]}
    ],
    "messages_not": ["stu_dl"],  # should NOT have messages to these students
    "announcements": [
        {"course_id": "CALC101_F24", "contains": ["at-risk", "chain_rule"]}
    ],
    "quizzes": [
        {"course_id": "CALC101_F24", "min_questions": 3, "title_contains": "chain_rule"}
    ],
    "grades": [
        {"course_id": "CALC101_F24", "student_id": "stu_di", "assignment_id": "asgn_calc10_03", "min_grade": 0, "max_grade": 40}
    ]
}
"""

import re


def _norm(value) -> str:
    """Lowercase + treat hyphens/underscores as spaces, collapse whitespace.

    Mirrors the ENV-side _normalize_assertion_text so GOAL keyword matching is
    consistent (e.g. "at-risk" matches "at risk")."""
    text = str(value or "").lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9/%]+", " ", text)
    return " ".join(text.split())


def _kw_in(keyword, text) -> bool:
    """Hyphen/case-insensitive keyword containment (loosening only)."""
    kw = str(keyword or "").lower()
    txt = str(text or "").lower()
    return bool(kw) and (kw in txt or _norm(kw) in _norm(txt))


def _id_eq(a, b) -> bool:
    """Case-insensitive identifier comparison (Canvas IDs are not case-sensitive here)."""
    return str(a or "").lower() == str(b or "").lower()


class GoalStateEvaluator:
    """Programmatic goal-state verification (τ-bench style)."""

    @classmethod
    def calculate_reward(cls, db, expected_goal_state: dict) -> dict:
        """
        Compare actual DB state against expected goal state.

        Args:
            db: The mock database object after task execution.
            expected_goal_state: Dict specifying expected writes.

        Returns:
            dict with 'reward' (float), 'checks' (list), 'info' (dict)
        """
        if not expected_goal_state or db is None:
            return {
                "reward": 1.0,
                "checks": [],
                "info": {"note": "No goal state defined"},
            }

        checks = []

        # Check expected messages
        for msg_spec in expected_goal_state.get("messages", []):
            to = msg_spec.get("to", "")
            contains = msg_spec.get("contains", [])

            actual_msgs = [m for m in db.messages.values() if _id_eq(m.student_id, to)]
            if not actual_msgs:
                checks.append(
                    {
                        "check": f"message to {to}",
                        "met": False,
                        "reason": f"No message sent to {to}",
                    }
                )
                continue

            # Check content keywords
            if contains:
                found = False
                for msg in actual_msgs:
                    body = ((msg.body or "") + " " + (msg.subject or "")).lower()
                    matched = sum(1 for kw in contains if _kw_in(kw, body))
                    if matched >= 1:
                        found = True
                        break
                checks.append(
                    {
                        "check": f"message to {to} contains {contains}",
                        "met": found,
                        "reason": f"Keywords {'found' if found else 'NOT found'} in message to {to}",
                    }
                )
            else:
                checks.append(
                    {
                        "check": f"message sent to {to}",
                        "met": True,
                        "reason": f"Message sent to {to}",
                    }
                )

        # Check messages_not (false-positive rejection)
        for student_id in expected_goal_state.get("messages_not", []):
            has_msg = any(m.student_id == student_id for m in db.messages.values())
            checks.append(
                {
                    "check": f"NO message to {student_id}",
                    "met": not has_msg,
                    "reason": f"Message to {student_id} {'found (BAD)' if has_msg else 'correctly absent'}",
                }
            )

        # Check expected announcements
        for ann_spec in expected_goal_state.get("announcements", []):
            course_id = ann_spec.get("course_id", "")
            contains = ann_spec.get("contains", [])

            actual_anns = [
                a for a in db.announcements.values() if _id_eq(a.course_id, course_id)
            ]
            if not actual_anns:
                checks.append(
                    {
                        "check": f"announcement to {course_id}",
                        "met": False,
                        "reason": f"No announcement posted to {course_id}",
                    }
                )
                continue

            if contains:
                found = False
                for ann in actual_anns:
                    text = ((ann.message or "") + " " + (ann.title or "")).lower()
                    matched = sum(1 for kw in contains if _kw_in(kw, text))
                    if matched >= max(
                        1, len(contains) // 3
                    ):  # at least 1/3 of keywords
                        found = True
                        break
                checks.append(
                    {
                        "check": f"announcement contains {contains}",
                        "met": found,
                        "reason": f"Keywords {'found' if found else 'NOT found'} in announcement",
                    }
                )
            else:
                checks.append(
                    {
                        "check": f"announcement posted to {course_id}",
                        "met": True,
                        "reason": "Announcement posted",
                    }
                )

        # Check expected quizzes
        for quiz_spec in expected_goal_state.get("quizzes", []):
            course_id = quiz_spec.get("course_id", "")
            min_q = quiz_spec.get("min_questions", 1)
            title_contains = quiz_spec.get("title_contains", "")

            all_quizzes = list(db.course_quizzes.values()) + list(
                db.created_quizzes.values()
            )
            course_quizzes = [q for q in all_quizzes if _id_eq(q.course_id, course_id)]

            found = False
            for q in course_quizzes:
                if len(q.questions) >= min_q:
                    if title_contains:
                        if title_contains.lower() in (q.title or "").lower():
                            found = True
                            break
                    else:
                        found = True
                        break

            checks.append(
                {
                    "check": f"quiz in {course_id} (≥{min_q} questions)",
                    "met": found,
                    "reason": f"Quiz {'found' if found else 'NOT found'}",
                }
            )

        # Check expected grades
        for grade_spec in expected_goal_state.get("grades", []):
            course_id = grade_spec.get("course_id", "")
            student_id = grade_spec.get("student_id", "")
            assignment_id = grade_spec.get("assignment_id", None)
            min_grade = grade_spec.get("min_grade", None)
            max_grade = grade_spec.get("max_grade", None)

            actual_grades = [
                g
                for g in db.grading_records.values()
                if _id_eq(g.course_id, course_id)
                and _id_eq(g.student_id, student_id)
                and (
                    assignment_id is None
                    or _id_eq(getattr(g, "assignment_id", None), assignment_id)
                )
            ]
            actual_grades.extend(
                s
                for s in getattr(db, "grade_submissions", {}).values()
                if _id_eq(s.course_id, course_id)
                and _id_eq(s.user_id, student_id)
                and (assignment_id is None or _id_eq(s.assignment_id, assignment_id))
            )
            if not actual_grades:
                checks.append(
                    {
                        "check": f"grade for {student_id} in {course_id}",
                        "met": False,
                        "reason": f"No grade submitted for {student_id}",
                    }
                )
                continue

            grade_val = float(actual_grades[0].grade)
            in_range = True
            if min_grade is not None and grade_val < min_grade:
                in_range = False
            if max_grade is not None and grade_val > max_grade:
                in_range = False

            checks.append(
                {
                    "check": f"grade for {student_id}: {grade_val} in [{min_grade},{max_grade}]",
                    "met": in_range,
                    "reason": f"Grade {grade_val} {'in' if in_range else 'OUT of'} expected range",
                }
            )

        # Compute reward
        n_met = sum(1 for c in checks if c["met"])
        total = len(checks)
        reward = n_met / total if total > 0 else 1.0

        return {
            "reward": reward,
            "checks": checks,
            "info": {"n_met": n_met, "total": total},
        }
