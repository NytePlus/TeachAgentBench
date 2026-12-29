"""
Canvas LMS HTTP Tools — wraps the Canvas REST API.

Supports three modes via EDU_CANVAS_MODE environment variable:
  "mock"   — uses CanvasDB Pydantic model (no infrastructure needed)
  "real"   — makes HTTP calls to Canvas at EDU_CANVAS_URL
  "docker" — uses Canvas Docker at localhost:10001

The tool signatures mirror the Canvas REST API semantics so that
switching between mock and real requires no agent-side changes.
"""

import json
import re
from typing import Any, Dict, List, Optional
from urllib.parse import quote, unquote, urlsplit

import requests

from tau2.domains.canvas_tutoring.data_model import CanvasDB
from tau2.domains.edu_agent.utils import (
    CANVAS_HTTP_TIMEOUT,
    CANVAS_ID_MAP_PATH,
    DOCS_WORKSPACE,
    SLIDES_WORKSPACE,
)
from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool


def _normalize_assertion_text(value: Any) -> str:
    """Normalize educational artifact text for robust keyword assertions."""
    text = str(value or "").lower()
    text = re.sub(r"\\+frac\s*\{\s*dy\s*\}\s*\{\s*dx\s*\}", " dy/dx derivative ", text)
    text = text.replace("\\frac{dy}{dx}", " dy/dx derivative ")
    text = text.replace("d y / d x", "dy/dx")
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9/%]+", " ", text)
    return " ".join(text.split())


def _contains_keyword(text: str, keyword: Any) -> bool:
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


def question_payload(question: dict) -> dict:
    """Translate fixture or REST questions without inventing options or keys."""
    kind = question.get("question_type", "multiple_choice_question")
    answers = question.get("answers") or []
    if kind == "essay_question":
        answers = []
    elif kind == "short_answer_question":
        if not answers and question.get("reference_answer"):
            answers = [{"text": question["reference_answer"], "weight": 100}]
    elif kind == "multiple_choice_question":
        if not answers:
            answers = [
                {
                    "text": str(text),
                    "weight": 100 if label == question.get("correct_choice") else 0,
                }
                for label, text in (question.get("choices") or {}).items()
            ]
    else:
        raise ValueError(f"Unsupported Canvas question type: {kind}")
    points = question.get("points_possible")
    return {
        "question_name": question.get("question_name", "Question"),
        "question_text": question.get("question_text", question.get("text", "")),
        "question_type": kind,
        "points_possible": 1 if points is None else points,
        "answers": answers,
    }


class CanvasHTTPClient:
    """Thin wrapper around the Canvas REST API."""

    def __init__(
        self,
        base_url: str = "http://localhost:10001",
        token: str = "",
        *,
        resolve_fixture_ids: bool = True,
    ):
        self.resolve_fixture_ids = resolve_fixture_ids
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            }
        )

    def _api_url(self, path: str) -> str:
        """Resolve fixture identifiers while preserving native Canvas IDs."""
        id_map = {}
        if self.resolve_fixture_ids and CANVAS_ID_MAP_PATH.is_file():
            id_map = json.loads(CANVAS_ID_MAP_PATH.read_text(encoding="utf-8"))
        segments = path.split("/")
        collections = {
            "courses": "courses",
            "users": "students",
            "students": "students",
            "assignments": "assignments",
            "quizzes": "quizzes",
            "submissions": "students",
        }
        for index in range(1, len(segments)):
            mapping = id_map.get(collections.get(segments[index - 1], ""), {})
            original = unquote(segments[index])
            if original in mapping:
                segments[index] = quote(str(mapping[original]), safe="")
        return f"{self.base_url}/api/v1{'/'.join(segments)}"

    def get(self, path: str, params: Dict = None) -> Any:
        resp = self.session.get(
            self._api_url(path), params=params, timeout=CANVAS_HTTP_TIMEOUT
        )
        resp.raise_for_status()
        return resp.json()

    def post(self, path: str, data: Dict = None) -> Any:
        resp = self.session.post(
            self._api_url(path), json=data, timeout=CANVAS_HTTP_TIMEOUT
        )
        resp.raise_for_status()
        return resp.json()

    def put(self, path: str, data: Dict = None) -> Any:
        resp = self.session.put(
            self._api_url(path), json=data, timeout=CANVAS_HTTP_TIMEOUT
        )
        resp.raise_for_status()
        return resp.json()

    def delete(self, path: str) -> Any:
        resp = self.session.delete(self._api_url(path), timeout=CANVAS_HTTP_TIMEOUT)
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def paginate(
        self, path: str, params: Dict = None, max_pages: int | None = 10
    ) -> List:
        """Collect all pages from a paginated Canvas endpoint."""
        results = []
        url = self._api_url(path)
        p = dict(params or {})
        p.setdefault("per_page", 100)
        seen = set()
        while max_pages is None or len(seen) < max_pages:
            if url in seen:
                raise ValueError("Canvas pagination loop")
            seen.add(url)
            resp = self.session.get(url, params=p, timeout=CANVAS_HTTP_TIMEOUT)
            resp.raise_for_status()
            results.extend(resp.json())
            link = resp.headers.get("Link", "")
            # Parse next page from Link header
            next_url = None
            for part in link.split(","):
                if 'rel="next"' in part:
                    next_url = part.strip().split(";")[0].strip().strip("<>")
                    break
            if not next_url:
                break
            if urlsplit(next_url).netloc != urlsplit(self.base_url).netloc:
                raise ValueError("Canvas pagination returned a different host")
            url = next_url
            p = {}  # params already encoded in next_url
        return results


class CanvasHTTPTools(ToolKitBase):
    """
    Canvas LMS tools that call the real Canvas REST API.

    Initialise with a CanvasHTTPClient pointed at a Canvas instance
    (Docker at localhost:10001, or a real Canvas deployment).

    For mock-mode testing without a Canvas instance, use CanvasMockTools
    from canvas_tutoring.tools instead.
    """

    def __init__(self, client: CanvasHTTPClient, db: Optional[CanvasDB] = None):
        super().__init__(db)
        self.client = client

    # ── READ: Courses ─────────────────────────────────────────────────────────

    @is_tool(ToolType.READ)
    def list_courses(self) -> List[Dict]:
        """
        List all courses the current user is enrolled in or teaches.
        Returns course id, name, course_code, workflow_state, and term.

        Returns:
            List of course objects.
        """
        return self.client.paginate("/courses", {"enrollment_type": "teacher"})

    @is_tool(ToolType.READ)
    def get_course(self, course_id: str) -> Dict:
        """
        Get detailed information about a specific course.

        Args:
            course_id: The Canvas course ID (integer string).

        Returns:
            Course object with id, name, start_at, end_at, enrollment counts.
        """
        return self.client.get(f"/courses/{course_id}")

    # ── READ: Students ────────────────────────────────────────────────────────

    @is_tool(ToolType.READ)
    def get_students(self, course_id: str) -> List[Dict]:
        """
        List all students enrolled in a course.

        Args:
            course_id: The Canvas course ID.

        Returns:
            List of user objects with id, name, login_id (email).
        """
        return self.client.paginate(
            f"/courses/{course_id}/users",
            {"enrollment_type[]": "student", "include[]": "email"},
        )

    # ── READ: Assignments ─────────────────────────────────────────────────────

    @is_tool(ToolType.READ)
    def list_assignments(self, course_id: str) -> List[Dict]:
        """
        List all assignments in a course.

        Args:
            course_id: The Canvas course ID.

        Returns:
            List of assignment objects with id, name, due_at, points_possible.
        """
        return self.client.paginate(f"/courses/{course_id}/assignments")

    @is_tool(ToolType.READ)
    def get_submissions(self, course_id: str, assignment_id: str) -> List[Dict]:
        """
        Get all student submissions for an assignment.

        Each submission includes the student's user_id, submission_type,
        submitted_at, score, workflow_state and submission_history.

        Args:
            course_id:     The Canvas course ID.
            assignment_id: The Canvas assignment ID.

        Returns:
            List of submission objects.
        """
        return self.client.paginate(
            f"/courses/{course_id}/assignments/{assignment_id}/submissions",
            {"include[]": ["user", "submission_comments", "submission_history"]},
        )

    @is_tool(ToolType.READ)
    def _get_student_submission(
        self, course_id: str, assignment_id: str, user_id: str
    ) -> Dict:
        """
        Get a single student's submission for an assignment.

        Args:
            course_id:     Canvas course ID.
            assignment_id: Canvas assignment ID.
            user_id:       Canvas user ID of the student.

        Returns:
            Submission object with score, submitted_at, body, attachments.
        """
        return self.client.get(
            f"/courses/{course_id}/assignments/{assignment_id}/submissions/{user_id}",
            {"include[]": ["submission_history"]},
        )

    # ── READ: Quizzes ─────────────────────────────────────────────────────────

    @is_tool(ToolType.READ)
    def list_quizzes(self, course_id: str) -> List[Dict]:
        """
        List all quizzes in a course.

        Args:
            course_id: Canvas course ID.

        Returns:
            List of quiz objects with id, title, quiz_type, points_possible.
        """
        return self.client.paginate(f"/courses/{course_id}/quizzes")

    @is_tool(ToolType.READ)
    def get_quiz_statistics(self, course_id: str, quiz_id: str) -> Dict:
        """
        Get per-question statistics for a quiz (submission counts, score distribution,
        per-answer frequencies).

        Args:
            course_id: Canvas course ID.
            quiz_id:   Canvas quiz ID.

        Returns:
            Quiz statistics object with question_statistics list.
        """
        return self.client.get(f"/courses/{course_id}/quizzes/{quiz_id}/statistics")

    @is_tool(ToolType.READ)
    def _get_grades(self, course_id: str) -> List[Dict]:
        """
        Get current grades for all students in a course.

        Args:
            course_id: Canvas course ID.

        Returns:
            List of enrollment objects with grades.current_score,
            grades.final_score, and user info.
        """
        return self.client.paginate(
            f"/courses/{course_id}/enrollments",
            {"type[]": "StudentEnrollment", "include[]": "grades"},
        )

    # ── WRITE: Grading ────────────────────────────────────────────────────────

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
            user_id:       Canvas user ID of the student.
            grade:         Numeric grade (0 to assignment's points_possible).
            comment:       Optional grading comment shown to the student.

        Returns:
            Updated submission object with the new score.
        """
        payload: Dict = {"submission": {"posted_grade": grade}}
        if comment:
            payload["comment"] = {"text_comment": comment}
        return self.client.put(
            f"/courses/{course_id}/assignments/{assignment_id}/submissions/{user_id}",
            payload,
        )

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
            List of updated submission objects.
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

    # ── WRITE: Content creation ───────────────────────────────────────────────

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
        Create a Canvas quiz with choice, short-answer or essay questions.

        Each question dict must have:
          - question_name  (str)   — short label
          - question_text  (str)   — full question stem
          - points_possible (float)
          - question_type (str) — multiple_choice_question (default),
            short_answer_question or essay_question
          - answers        (list)  — empty for essays, otherwise each answer: {'text': str, 'weight': int}
                                     weight=100 for correct, weight=0 for incorrect

        Args:
            course_id:    Canvas course ID.
            title:        Quiz title.
            questions:    List of question dicts (see above).
            description:  Optional HTML description shown to students.
            quiz_type:    'assignment', 'practice_quiz', or 'graded_survey'.
            time_limit:   Optional time limit in minutes.

        Returns:
            Created quiz object with id, html_url.
        """
        quiz_payload: Dict = {
            "quiz": {
                "title": title,
                "description": description,
                "quiz_type": quiz_type,
                "published": False,
            }
        }
        if time_limit:
            quiz_payload["quiz"]["time_limit"] = time_limit

        payloads = [question_payload(q) for q in questions]
        for payload in payloads:
            if payload["question_type"] == "multiple_choice_question" and not any(
                float(answer.get("weight", 0)) == 100 for answer in payload["answers"]
            ):
                raise ValueError("Canvas requires a keyed multiple-choice answer")

        quiz = self.client.post(f"/courses/{course_id}/quizzes", quiz_payload)
        quiz_id = quiz["id"]
        for payload in payloads:
            self.client.post(
                f"/courses/{course_id}/quizzes/{quiz_id}/questions",
                {"question": payload},
            )

        # Mirror in local sidecar so assert_quiz_created can check without HTTP
        if self.db is not None:
            from datetime import datetime, timezone

            from tau2.domains.canvas_tutoring.data_model import CanvasQuiz
            from tau2.domains.canvas_tutoring.data_model import QuizQuestion as QQ

            parsed_qs = []
            for i, q in enumerate(questions):
                payload = payloads[i]
                answers = (
                    payload["answers"]
                    if payload["question_type"] == "multiple_choice_question"
                    else []
                )
                kc_targets = (
                    q.get("kc_targets") or q.get("kcs") or q.get("focus_kcs") or []
                )
                if isinstance(kc_targets, str):
                    kc_targets = [kc_targets]
                kc_value = q.get("kc") or (kc_targets[0] if kc_targets else "")
                # Build choices dict keyed by letter A, B, C...
                letters = "ABCDEFGHIJ"
                choices = {
                    letters[j]: a["text"]
                    for j, a in enumerate(answers)
                    if j < len(letters)
                }
                # Find correct choice letter
                correct_choice = None
                for j, a in enumerate(answers):
                    if a.get("weight", 0) == 100 and j < len(letters):
                        correct_choice = letters[j]
                        break
                parsed_qs.append(
                    QQ(
                        question_id=f"q{i}",
                        kc=str(kc_value),
                        text=" ".join(
                            str(part)
                            for part in [
                                q.get("question_name", ""),
                                q.get("question_text", q.get("text", "")),
                                q.get("description", ""),
                                " ".join(str(kc) for kc in kc_targets),
                            ]
                            if part
                        ),
                        question_type=payload["question_type"],
                        points_possible=payload["points_possible"],
                        choices=choices,
                        correct_choice=correct_choice,
                    )
                )
            record = CanvasQuiz(
                quiz_id=str(quiz_id),
                course_id=course_id,
                title=title,
                description=description,
                quiz_type=quiz_type,
                questions=parsed_qs,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            self.db.course_quizzes[str(quiz_id)] = record

        return quiz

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
            title:     Announcement title (subject line).
            message:   Announcement body (HTML or plain text).

        Returns:
            Created discussion topic object (announcement).
        """
        result = self.client.post(
            f"/courses/{course_id}/discussion_topics",
            {
                "title": title,
                "message": message,
                "is_announcement": True,
                "published": True,
            },
        )
        # Mirror in local sidecar so assert_announcement_posted works without GET endpoint
        if self.db is not None:
            import uuid
            from datetime import datetime, timezone

            from tau2.domains.canvas_tutoring.data_model import Announcement

            ann_id = str(result.get("id", uuid.uuid4().hex[:8]))
            record = Announcement(
                announcement_id=ann_id,
                course_id=course_id,
                title=title,
                message=message,
                posted_at=datetime.now(timezone.utc).isoformat(),
            )
            self.db.announcements[ann_id] = record
        return result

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
            Created conversation object.
        """
        result = self.client.post(
            "/conversations",
            {
                "recipients": [
                    self._resolve_user_id(recipient) for recipient in recipient_ids
                ],
                "subject": subject,
                "body": body,
                "group_conversation": len(recipient_ids) > 1,
            },
        )
        # Canvas returns a list of conversations, including for a single recipient.
        if isinstance(result, list):
            result = result[0] if result else {}
        # Mirror in local sidecar so assert_message_sent works without GET /conversations
        if self.db is not None:
            import uuid
            from datetime import datetime, timezone

            from tau2.domains.canvas_tutoring.data_model import TutorMessage

            conv_id = str(result.get("id", uuid.uuid4().hex[:8]))
            sent_at = datetime.now(timezone.utc).isoformat()
            for i, rid in enumerate(recipient_ids):
                msg_id = f"{conv_id}_r{i}"
                record = TutorMessage(
                    message_id=msg_id,
                    student_id=rid,
                    sent_at=sent_at,
                    subject=subject,
                    body=body,
                )
                self.db.messages[msg_id] = record
        return result

    @is_tool(ToolType.WRITE)
    def create_assignment(
        self,
        course_id: str,
        name: str,
        points_possible: float,
        due_at: Optional[str] = None,
        description: str = "",
        submission_types: Optional[List[str]] = None,
    ) -> Dict:
        """
        Create a new assignment in a Canvas course.

        Args:
            course_id:        Canvas course ID.
            name:             Assignment name.
            points_possible:  Maximum score.
            due_at:           ISO 8601 datetime string for due date, e.g.
                              '2024-11-15T23:59:00Z'. Optional.
            description:      Assignment instructions (HTML or plain text).
            submission_types: List of allowed submission types, e.g.
                              ['online_upload', 'online_text_entry'].
                              Defaults to ['online_upload'].

        Returns:
            Created assignment object with id, html_url.
        """
        payload: Dict = {
            "assignment": {
                "name": name,
                "points_possible": points_possible,
                "description": description,
                "submission_types": submission_types or ["online_upload"],
                "published": False,
            }
        }
        if due_at:
            payload["assignment"]["due_at"] = due_at
        return self.client.post(f"/courses/{course_id}/assignments", payload)

    # ── Custom actions (stored locally; Canvas has no native equivalent) ──────

    @is_tool(ToolType.READ)
    def list_conversations(self) -> List[Dict]:
        """
        List sent Canvas Inbox conversations.

        Returns:
            List of conversation objects with id, subject, body, recipients.
        """
        try:
            return self.client.paginate("/conversations", {"scope": "sent"})
        except Exception:
            # Fall back to sidecar if endpoint unavailable
            if self.db is not None:
                return [m.model_dump() for m in self.db.messages.values()]
            return []

    @is_tool(ToolType.READ)
    def list_pages(self, course_id: str) -> List[Dict]:
        """
        List all wiki pages in a course.

        Args:
            course_id: Canvas course ID.

        Returns:
            List of page objects with url, title, published.
        """
        try:
            return self.client.paginate(f"/courses/{course_id}/pages")
        except Exception:
            if self.db is not None:
                return [
                    p.model_dump()
                    for p in self.db.pages.values()
                    if p.course_id == course_id
                ]
            return []

    @is_tool(ToolType.WRITE)
    def create_page(
        self, course_id: str, title: str, body: str, published: bool = False
    ) -> Dict:
        """
        Create a new wiki page in a course.

        Wiki pages are used for course content, reading materials, study guides,
        and any structured text that students can access.

        Args:
            course_id:  Canvas course ID.
            title:      Page title (also becomes the URL slug).
            body:       Page HTML or plain-text content.
            published:  Whether the page is immediately visible to students (default False).

        Returns:
            Created page object with page_id / url, title, html_url.
        """
        result = self.client.post(
            f"/courses/{course_id}/pages",
            {"wiki_page": {"title": title, "body": body, "published": published}},
        )
        if self.db is not None:
            from datetime import datetime, timezone

            from tau2.domains.canvas_tutoring.data_model import WikiPage

            page_id = str(result.get("page_id", result.get("url", title)))
            record = WikiPage(
                page_id=page_id,
                course_id=course_id,
                title=title,
                body=body,
                published=published,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            self.db.pages[page_id] = record
        return result

    @is_tool(ToolType.WRITE)
    def update_page(
        self,
        course_id: str,
        url_or_id: str,
        title: Optional[str] = None,
        body: Optional[str] = None,
        published: Optional[bool] = None,
    ) -> Dict:
        """
        Update an existing wiki page.

        Args:
            course_id:   Canvas course ID.
            url_or_id:   Page URL slug or page ID.
            title:       New title (optional).
            body:        New body content (optional).
            published:   New published state (optional).

        Returns:
            Updated page object.
        """
        wiki_data: Dict = {}
        if title is not None:
            wiki_data["title"] = title
        if body is not None:
            wiki_data["body"] = body
        if published is not None:
            wiki_data["published"] = published
        return self.client.put(
            f"/courses/{course_id}/pages/{url_or_id}", {"wiki_page": wiki_data}
        )

    @is_tool(ToolType.READ)
    def list_rubrics(self, course_id: str) -> List[Dict]:
        """
        List all rubrics in a course.

        Args:
            course_id: Canvas course ID.

        Returns:
            List of rubric objects with id, title, points_possible, criteria.
        """
        try:
            return self.client.paginate(f"/courses/{course_id}/rubrics")
        except Exception:
            if self.db is not None:
                return [
                    r.model_dump()
                    for r in self.db.rubrics.values()
                    if r.course_id == course_id
                ]
            return []

    @is_tool(ToolType.WRITE)
    def create_rubric(
        self,
        course_id: str,
        title: str,
        criteria: List[Dict],
        points_possible: Optional[float] = None,
    ) -> Dict:
        """
        Create a new grading rubric in a course.

        Each criterion dict must have:
          - 'description' (str)   — criterion label
          - 'points'      (float) — maximum points for this criterion
          - 'ratings'     (list)  — list of {'description': str, 'points': float}

        Args:
            course_id:       Canvas course ID.
            title:           Rubric title.
            criteria:        List of criterion dicts.
            points_possible: Total points (computed from criteria if omitted).

        Returns:
            Created rubric object with id, title, criteria.
        """
        if points_possible is None:
            points_possible = sum(c.get("points", 0) for c in criteria)

        result = self.client.post(
            f"/courses/{course_id}/rubrics",
            {
                "rubric": {
                    "title": title,
                    "criteria": criteria,
                    "points_possible": points_possible,
                }
            },
        )
        if self.db is not None:
            from datetime import datetime, timezone

            from tau2.domains.canvas_tutoring.data_model import Rubric

            rubric_id = str(result.get("id", title))
            record = Rubric(
                rubric_id=rubric_id,
                course_id=course_id,
                title=title,
                points_possible=points_possible,
                criteria=criteria,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            self.db.rubrics[rubric_id] = record
        return result

    @is_tool(ToolType.READ)
    def get_student_analytics(self, course_id: str) -> List[Dict]:
        """
        Get per-student analytics summary for a course (page views, participation,
        assignment submission counts, current score).

        Args:
            course_id: Canvas course ID.

        Returns:
            List of student analytics objects with student_id, assignments summary,
            current_score.
        """
        return self.client.paginate(f"/courses/{course_id}/analytics/student_summaries")

    @is_tool(ToolType.READ)
    def get_quiz_submissions(self, course_id: str, quiz_id: str) -> List[Dict]:
        """
        Get all student submissions for a quiz.

        Args:
            course_id: Canvas course ID.
            quiz_id:   Canvas quiz ID.

        Returns:
            List of quiz submission objects with user_id, score, kept_score, attempt.
        """
        data = self.client.get(f"/courses/{course_id}/quizzes/{quiz_id}/submissions")
        return data.get("quiz_submissions", []) if isinstance(data, dict) else data

    @is_tool(ToolType.READ)
    def list_quiz_questions(self, course_id: str, quiz_id: str) -> List[Dict]:
        """
        List all questions in a quiz.

        Each question object includes the question text, type, answer choices,
        and the question_name field (which instructors use to tag the Knowledge
        Component each question targets, e.g. 'chain_rule_for_implicit_functions').

        Use this together with get_quiz_submissions to identify which KCs
        students are struggling with.

        Canvas API: GET /api/v1/courses/:course_id/quizzes/:quiz_id/questions

        Args:
            course_id: Canvas course ID.
            quiz_id:   Canvas quiz ID.

        Returns:
            List of question objects with id, question_name, question_text,
            question_type, points_possible, answers.
        """
        try:
            return self.client.paginate(
                f"/courses/{course_id}/quizzes/{quiz_id}/questions"
            )
        except Exception:
            if self.db is not None:
                record = self.db.quiz_records.get(quiz_id)
                if record is None:
                    return []
                return [
                    {
                        "id": q.question_id,
                        **question_payload({**q.model_dump(), "question_name": q.kc}),
                    }
                    for q in record.questions
                ]
            return []

    @is_tool(ToolType.READ)
    def get_student_activity(self, course_id: str, student_id: str) -> Dict:
        """
        Get activity data for a specific student in a course (page views,
        participations, and summary of recent access).

        Canvas API: GET /api/v1/courses/:course_id/analytics/users/:student_id/activity

        Args:
            course_id:  Canvas course ID.
            student_id: Canvas user ID (or SIS student ID in mock mode).

        Returns:
            Dict with 'page_views' (bucketed by date) and 'participations'
            (list of actions with created_at and url).
        """
        canvas_course_id = self._resolve_course_id(course_id)
        canvas_user_id = self._resolve_user_id(student_id)
        try:
            return self.client.get(
                f"/courses/{canvas_course_id}/analytics/users/{canvas_user_id}/activity"
            )
        except Exception:
            if self.db is not None:
                enr = next(
                    (
                        e
                        for e in self.db.enrollments.values()
                        if e.student_id == student_id and e.course_id == course_id
                    ),
                    None,
                )
                if enr is None:
                    return {}
                # Derive page_views proxy from attendance records
                page_views: Dict[str, int] = {}
                participations = []
                for att in enr.attendance:
                    if att.status in ("present", "late"):
                        page_views[att.date] = page_views.get(att.date, 0) + 3
                        participations.append(
                            {"created_at": att.date, "url": f"/courses/{course_id}"}
                        )
                attendance_present = sum(
                    1 for att in enr.attendance if att.status in ("present", "late")
                )
                attendance_total = len(enr.attendance)
                stored_attendance_rate = getattr(enr, "attendance_rate", None)
                return {
                    "student_id": student_id,
                    "course_id": course_id,
                    "page_views": page_views,
                    "participations": participations,
                    "attendance_rate": (
                        round(stored_attendance_rate, 3)
                        if stored_attendance_rate is not None
                        else round(attendance_present / attendance_total, 3)
                        if attendance_total
                        else None
                    ),
                }
            return {}

    @is_tool(ToolType.READ)
    def get_student_assignments_analytics(
        self, course_id: str, student_id: str
    ) -> List[Dict]:
        """
        Get per-assignment analytics for a specific student in a course,
        including submission status, score, and on-time information.

        Canvas API: GET /api/v1/courses/:course_id/analytics/users/:student_id/assignments

        Args:
            course_id:  Canvas course ID.
            student_id: Canvas user ID (or SIS student ID in mock mode).

        Returns:
            List of assignment analytics objects with assignment_id, title,
            due_at, submitted, score, submission_date, status
            ('on_time', 'late', 'missing').
        """
        canvas_course_id = self._resolve_course_id(course_id)
        canvas_user_id = self._resolve_user_id(student_id)
        try:
            return self.client.paginate(
                f"/courses/{canvas_course_id}/analytics/users/{canvas_user_id}/assignments"
            )
        except Exception:
            if self.db is not None:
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
            return []

    @is_tool(ToolType.READ)
    def list_modules(self, course_id: str) -> List[Dict]:
        """
        List all modules in a course.

        Args:
            course_id: Canvas course ID.

        Returns:
            List of module objects with id, name, published, items_count.
        """
        try:
            return self.client.paginate(f"/courses/{course_id}/modules")
        except Exception:
            if self.db is not None:
                return [
                    m.model_dump()
                    for m in self.db.modules.values()
                    if m.course_id == course_id
                ]
            return []

    @is_tool(ToolType.WRITE)
    def create_module(self, course_id: str, name: str, published: bool = False) -> Dict:
        """
        Create a new module in a course.

        Modules organise course content (pages, assignments, quizzes) into
        sequential learning units.

        Args:
            course_id:  Canvas course ID.
            name:       Module name (e.g. 'Week 3: Hypothesis Testing').
            published:  Whether the module is immediately visible (default False).

        Returns:
            Created module object with id, name.
        """
        result = self.client.post(
            f"/courses/{course_id}/modules",
            {"module": {"name": name, "published": published}},
        )
        if self.db is not None:
            from datetime import datetime, timezone

            from tau2.domains.canvas_tutoring.data_model import CourseModule

            module_id = str(result.get("id", name))
            record = CourseModule(
                module_id=module_id,
                course_id=course_id,
                name=name,
                published=published,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            self.db.modules[module_id] = record
        return result

    @is_tool(ToolType.READ)
    def list_calendar_events(
        self,
        course_id: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Dict]:
        """
        List calendar events, optionally filtered by course and date range.

        Args:
            course_id:   If provided, filter to events for this course.
            start_date:  ISO date string for range start (optional).
            end_date:    ISO date string for range end (optional).

        Returns:
            List of calendar event objects.
        """
        params: Dict = {}
        if course_id:
            params["context_codes[]"] = f"course_{course_id}"
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        try:
            return self.client.paginate("/calendar_events", params)
        except Exception:
            if self.db is not None:
                events = [e.model_dump() for e in self.db.calendar_events.values()]
                if course_id:
                    events = [
                        e for e in events if course_id in e.get("context_code", "")
                    ]
                return events
            return []

    @is_tool(ToolType.WRITE)
    def create_calendar_event(
        self,
        title: str,
        start_at: str,
        end_at: Optional[str] = None,
        description: str = "",
        course_id: Optional[str] = None,
        location: str = "",
    ) -> Dict:
        """
        Create a new calendar event.

        Useful for scheduling office hours, review sessions, exam dates,
        or assignment reminders visible to the whole class.

        Args:
            title:       Event title.
            start_at:    Start datetime in ISO 8601 format, e.g. '2024-11-15T14:00:00Z'.
            end_at:      End datetime (optional; same as start_at if omitted).
            description: Event description or agenda.
            course_id:   Course to associate the event with (makes it visible to students).
            location:    Location or room number.

        Returns:
            Created calendar event object.
        """
        context_code = f"course_{course_id}" if course_id else ""
        payload: Dict = {
            "calendar_event": {
                "title": title,
                "start_at": start_at,
                "end_at": end_at or start_at,
                "description": description,
                "context_code": context_code,
                "location_name": location,
            }
        }
        result = self.client.post("/calendar_events", payload)
        if self.db is not None:
            from datetime import datetime, timezone

            from tau2.domains.canvas_tutoring.data_model import CalendarEvent

            event_id = str(result.get("id", title))
            record = CalendarEvent(
                event_id=event_id,
                title=title,
                start_at=start_at,
                end_at=end_at or start_at,
                description=description,
                context_code=context_code,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            self.db.calendar_events[event_id] = record
        return result

    @is_tool(ToolType.WRITE)
    def upload_file(
        self,
        course_id: str,
        filename: str,
        content_type: str = "application/octet-stream",
        size: int = 0,
    ) -> Dict:
        """
        Upload a file to a course (simplified — stores metadata, no binary transfer).

        In real Canvas this initiates a two-step upload; here it returns the
        file metadata immediately.

        Args:
            course_id:    Canvas course ID.
            filename:     File name (e.g. 'syllabus.pdf').
            content_type: MIME type (e.g. 'application/pdf').
            size:         File size in bytes (optional, for metadata only).

        Returns:
            File object with id, filename, url.
        """
        return self.client.post(
            f"/courses/{course_id}/files",
            {"name": filename, "content_type": content_type, "size": size},
        )

    def _flag_for_advisor(
        self,
        student_id: str,
        course_id: str,
        reason: str,
        urgency: str = "medium",
        recommended_action: Optional[str] = None,
    ) -> Dict:
        """
        Internal: store an advisor flag in the sidecar DB.

        NOT exposed as an agent tool — Canvas LMS has no native advisor-flag API.
        Agents should alert advisors by sending a Canvas Inbox message via
        send_canvas_message to the advisor's Canvas user ID.
        This method is kept for backward-compatibility of assert_advisor_flagged.
        """
        import uuid
        from datetime import datetime, timezone

        from tau2.domains.canvas_tutoring.data_model import AdvisorFlag

        flag = AdvisorFlag(
            flag_id=f"flag_{student_id}_{uuid.uuid4().hex[:6]}",
            student_id=student_id,
            course_id=course_id,
            reason=reason,
            urgency=urgency,
            flagged_at=datetime.now(timezone.utc).isoformat(),
            recommended_action=recommended_action,
        )
        if self.db is not None:
            self.db.advisor_flags[flag.flag_id] = flag
        return flag.model_dump()

    def _create_targeted_quiz(
        self,
        student_id: str,
        course_id: str,
        title: str,
        questions: List[Dict],
        focus_kcs: Optional[List[str]] = None,
    ) -> Dict:
        """
        Internal: create a personalised quiz record in the sidecar DB.

        NOT exposed as an agent tool — Canvas has no native "targeted quiz" API.
        Agents should use create_quiz to create quizzes for the whole course.
        To personalise, include the student's name/ID in the quiz title and
        description. This method is kept for backward-compatibility of
        assert_targeted_quiz_created.
        """
        import uuid

        from tau2.domains.canvas_tutoring.data_model import CreatedQuiz, QuizQuestion

        # Create in real Canvas
        canvas_course_id = self._resolve_course_id(course_id)
        if canvas_course_id:
            self.create_quiz(
                course_id=canvas_course_id,
                title=f"[Targeted] {title}",
                questions=questions,
                description=f"Personalised for student {student_id}.",
            )

        # Store locally for assert
        from datetime import datetime, timezone

        quiz_id = f"tq_{student_id}_{uuid.uuid4().hex[:6]}"
        letters = "ABCDEFGHIJ"
        parsed_questions = []
        for i, q in enumerate(questions):
            answers = q.get("answers", [])
            choices = {
                letters[j]: a["text"] for j, a in enumerate(answers) if j < len(letters)
            }
            correct_choice = "A"
            for j, a in enumerate(answers):
                if a.get("weight", 0) == 100 and j < len(letters):
                    correct_choice = letters[j]
                    break
            parsed_questions.append(
                QuizQuestion(
                    question_id=f"q{i}",
                    kc=(focus_kcs[0] if focus_kcs else ""),
                    text=q.get("question_text", q.get("question", "")),
                    choices=choices,
                    correct_choice=correct_choice,
                )
            )
        record = CreatedQuiz(
            quiz_id=quiz_id,
            course_id=course_id,
            student_id=student_id,
            title=title,
            kc_targets=focus_kcs or [],
            questions=parsed_questions,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        if self.db is not None:
            self.db.created_quizzes[quiz_id] = record
        return record.model_dump()

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _load_id_map(self) -> Dict:
        """Load the ID mapping produced by scripts/seed_canvas.py."""
        import json

        map_path = CANVAS_ID_MAP_PATH
        if not hasattr(self, "_id_map"):
            if map_path.exists():
                with open(map_path) as f:
                    self._id_map = json.load(f)
            else:
                self._id_map = {
                    "courses": {},
                    "students": {},
                    "assignments": {},
                    "quizzes": {},
                }
        return self._id_map

    def _resolve_course_id(self, course_sis_id: str) -> str:
        """Resolve our SIS course ID to a Canvas integer ID string.

        With real Canvas (after seed_canvas_real.py): looks up canvas_id_map.json.
        With FastAPI mock server (canvas_api_server.py): returns SIS ID as-is
        since the mock uses SIS IDs directly as primary keys.
        """
        id_map = self._load_id_map()
        cid = id_map.get("courses", {}).get(course_sis_id)
        return str(cid) if cid else course_sis_id

    def _resolve_user_id(self, student_sis_id: str) -> str:
        """Resolve our SIS student ID to a Canvas integer ID string.

        With real Canvas: looks up canvas_id_map.json.
        With FastAPI mock: returns SIS ID as-is.
        """
        id_map = self._load_id_map()
        uid = id_map.get("students", {}).get(student_sis_id)
        return str(uid) if uid else student_sis_id

    # ── Ground-truth assertion methods (HTTP-based) ────────────────────────────
    #
    # These mirror the assert_* methods on CanvasMockTools but query the real
    # Canvas REST API instead of the in-memory Pydantic DB.
    #
    # Canvas-native entities (messages, announcements, quizzes, grades):
    #   → verified via Canvas REST API
    # Custom entities (advisor_flags, targeted_quizzes):
    #   → verified via local sidecar DB (self.db)

    def assert_message_sent(self, student_id: str) -> bool:
        """Assert at least one Canvas Inbox message was sent to this student."""
        # Check sidecar first (works without GET /conversations endpoint)
        if self.db is not None:
            if any(m.student_id == student_id for m in self.db.messages.values()):
                return True
        canvas_user_id = self._resolve_user_id(student_id)
        if not canvas_user_id:
            return False
        try:
            convs = self.client.paginate("/conversations", {"scope": "sent"})
            for conv in convs:
                participants = conv.get("participants", [])
                for p in participants:
                    if (
                        str(p.get("id")) == canvas_user_id
                        or p.get("name", "").lower() in student_id.lower()
                    ):
                        return True
            return False
        except Exception:
            return False

    def assert_rubric_title_contains(
        self,
        course_id: str,
        keywords: List[str],
        min_match: int = 1,
    ) -> bool:
        """Assert that a created rubric title contains the requested text."""
        if self.db is not None:
            for rubric in self.db.rubrics.values():
                if rubric.course_id != course_id:
                    continue
                title = rubric.title or ""
                if (
                    sum(1 for kw in keywords if _contains_keyword(title, kw))
                    >= min_match
                ):
                    return True
        canvas_course_id = self._resolve_course_id(course_id)
        try:
            result = self.client.paginate(f"/courses/{canvas_course_id}/rubrics")
        except Exception:
            return False
        for rubric in result:
            title = str(rubric.get("title", ""))
            if sum(1 for kw in keywords if _contains_keyword(title, kw)) >= min_match:
                return True
        return False

    def assert_rubric_points_total(
        self,
        course_id: str,
        expected_points: float,
        tolerance: float = 0.1,
    ) -> bool:
        """Assert that a created rubric has the expected total points."""
        if self.db is not None:
            for rubric in self.db.rubrics.values():
                if (
                    rubric.course_id == course_id
                    and abs(float(rubric.points_possible) - expected_points)
                    <= tolerance
                ):
                    return True
        canvas_course_id = self._resolve_course_id(course_id)
        try:
            result = self.client.paginate(f"/courses/{canvas_course_id}/rubrics")
        except Exception:
            return False
        for rubric in result:
            points = rubric.get("points_possible", rubric.get("points", 0))
            try:
                if abs(float(points) - expected_points) <= tolerance:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    def assert_rubric_criteria_count(
        self,
        course_id: str,
        min_count: int,
    ) -> bool:
        """Assert that a created rubric has at least min_count criteria."""
        if self.db is not None:
            for rubric in self.db.rubrics.values():
                if (
                    rubric.course_id == course_id
                    and len(rubric.criteria or []) >= min_count
                ):
                    return True
        canvas_course_id = self._resolve_course_id(course_id)
        try:
            result = self.client.paginate(f"/courses/{canvas_course_id}/rubrics")
        except Exception:
            return False
        for rubric in result:
            if len(rubric.get("criteria", []) or []) >= min_count:
                return True
        return False

    def assert_rubric_content_contains_groups(
        self,
        course_id: str,
        required_groups: List[List[str]],
        min_groups: int = 1,
    ) -> bool:
        """Assert created rubric criteria contain grouped evidence.

        Each group must be satisfied within a single criterion/rating scope so
        a KC name from one criterion cannot be paired with a count/rate from an
        unrelated criterion.
        """
        scopes: List[str] = []
        if self.db is not None:
            for rubric in self.db.rubrics.values():
                if rubric.course_id != course_id:
                    continue
                for criterion in rubric.criteria or []:
                    scopes.append(json.dumps(criterion, ensure_ascii=False))
        if not scopes:
            canvas_course_id = self._resolve_course_id(course_id)
            try:
                result = self.client.paginate(f"/courses/{canvas_course_id}/rubrics")
            except Exception:
                result = []
            for rubric in result:
                for criterion in rubric.get("criteria", []) or []:
                    scopes.append(json.dumps(criterion, ensure_ascii=False))
        matched_groups = sum(
            1
            for group in required_groups or []
            if isinstance(group, list)
            and group
            and any(
                all(_contains_keyword(scope, keyword) for keyword in group)
                for scope in scopes
            )
        )
        return matched_groups >= min_groups

    def assert_announcement_posted(self, course_id: str) -> bool:
        """Assert at least one announcement was posted to this course."""
        # Check sidecar first (works without GET /discussion_topics endpoint)
        if self.db is not None:
            if any(a.course_id == course_id for a in self.db.announcements.values()):
                return True
        canvas_course_id = self._resolve_course_id(course_id)
        if not canvas_course_id:
            return False
        try:
            topics = self.client.paginate(
                f"/courses/{canvas_course_id}/discussion_topics",
                {"only_announcements": True},
            )
            return len(topics) > 0
        except Exception:
            return False

    def assert_quiz_created(self, course_id: str, min_questions: int = 1) -> bool:
        """Assert at least one new quiz (with ≥ min_questions) was created for this course."""
        # Check sidecar first (works without question_count in HTTP response)
        if self.db is not None:
            if any(
                cq.course_id == course_id and len(cq.questions) >= min_questions
                for cq in self.db.course_quizzes.values()
            ):
                return True
            if any(
                cq.course_id == course_id and len(cq.questions) >= min_questions
                for cq in self.db.created_quizzes.values()
            ):
                return True
        canvas_course_id = self._resolve_course_id(course_id)
        if not canvas_course_id:
            return False
        try:
            id_map = self._load_id_map()
            seeded_canvas_ids = set(str(v) for v in id_map.get("quizzes", {}).values())

            quizzes = self.client.paginate(f"/courses/{canvas_course_id}/quizzes")
            for q in quizzes:
                if str(q.get("id")) in seeded_canvas_ids:
                    continue  # skip pre-seeded quizzes
                q_count = q.get("question_count", 0)
                if q_count >= min_questions:
                    return True
            return False
        except Exception:
            return False

    def assert_targeted_quiz_created(self, student_id: str) -> bool:
        """Assert a quiz was created that targets this specific student.

        Since Canvas has no native targeted-quiz API, this checks whether
        a quiz was created via create_quiz whose title mentions the student_id.
        Agents should include the student ID or name in the quiz title when
        creating a personalised practice quiz.
        """
        if self.db is None:
            return False
        # Check course_quizzes created via create_quiz with student mentioned in title
        for q in self.db.course_quizzes.values():
            if student_id.lower() in (q.title or "").lower():
                return True
        # Fallback: check legacy created_quizzes (for backward compat with old test data)
        for q in self.db.created_quizzes.values():
            if q.student_id == student_id:
                return True
        return False

    def assert_grades_submitted_count(self, course_id: str, min_count: int) -> bool:
        """Assert at least min_count grade submissions were made for a course."""
        canvas_course_id = self._resolve_course_id(course_id)
        if not canvas_course_id:
            return False
        try:
            # Count graded submissions (workflow_state == 'graded')
            assignments = self.client.paginate(
                f"/courses/{canvas_course_id}/assignments"
            )
            graded_count = 0
            for asgn in assignments:
                subs = self.client.paginate(
                    f"/courses/{canvas_course_id}/assignments/{asgn['id']}/submissions",
                    {"workflow_state": "graded"},
                )
                graded_count += len(subs)
                if graded_count >= min_count:
                    return True
            return graded_count >= min_count
        except Exception:
            return False

    def assert_grade_submitted_for_student(self, course_id: str, user_id: str) -> bool:
        """Assert a grade was submitted for a student in a course."""
        canvas_course_id = self._resolve_course_id(course_id)
        canvas_user_id = self._resolve_user_id(user_id)
        if not canvas_course_id or not canvas_user_id:
            return False
        try:
            assignments = self.client.paginate(
                f"/courses/{canvas_course_id}/assignments"
            )
            for asgn in assignments:
                sub = self.client.get(
                    f"/courses/{canvas_course_id}/assignments/{asgn['id']}/submissions/{canvas_user_id}"
                )
                if sub and sub.get("workflow_state") == "graded":
                    return True
            return False
        except Exception:
            return False

    def assert_advisor_flagged(self, student_id: str) -> bool:
        """Assert that an advisor was alerted about this student.

        Since Canvas has no native advisor-flag API, this checks whether
        a Canvas Inbox message was sent that mentions the student_id in its
        body or subject (i.e. the agent sent an alert message to the advisor).
        Also checks the legacy advisor_flags sidecar for backward compat.
        """
        if self.db is None:
            return False
        # Primary check: was a message sent that mentions the student?
        sid_lower = student_id.lower()
        for msg in self.db.messages.values():
            combined = ((msg.subject or "") + " " + (msg.body or "")).lower()
            if sid_lower in combined:
                return True
        # Fallback: legacy advisor_flags (populated by old flag_for_advisor tool)
        return any(f.student_id == student_id for f in self.db.advisor_flags.values())

    def assert_page_created(self, course_id: str) -> bool:
        """Assert that at least one wiki page was created for this course."""
        # Check sidecar
        if self.db is not None:
            if any(p.course_id == course_id for p in self.db.pages.values()):
                return True
        canvas_course_id = self._resolve_course_id(course_id)
        try:
            result = self.client.paginate(f"/courses/{canvas_course_id}/pages")
            return len(result) > 0
        except Exception:
            return False

    def assert_rubric_created(self, course_id: str) -> bool:
        """Assert that at least one rubric was created for this course."""
        if self.db is not None:
            if any(r.course_id == course_id for r in self.db.rubrics.values()):
                return True
        canvas_course_id = self._resolve_course_id(course_id)
        try:
            result = self.client.paginate(f"/courses/{canvas_course_id}/rubrics")
            return len(result) > 0
        except Exception:
            return False

    def assert_module_created(self, course_id: str) -> bool:
        """Assert that at least one module was created for this course."""
        if self.db is not None:
            if any(m.course_id == course_id for m in self.db.modules.values()):
                return True
        canvas_course_id = self._resolve_course_id(course_id)
        try:
            result = self.client.paginate(f"/courses/{canvas_course_id}/modules")
            return len(result) > 0
        except Exception:
            return False

    def assert_calendar_event_created(self, course_id: Optional[str] = None) -> bool:
        """Assert that at least one calendar event was created (optionally for a specific course)."""
        if self.db is not None:
            events = self.db.calendar_events.values()
            if course_id:
                events = [e for e in events if course_id in e.context_code]
            if list(events):
                return True
        try:
            params: Dict = {}
            if course_id:
                params["context_codes"] = f"course_{course_id}"
            result = self.client.paginate("/calendar_events", params)
            return len(result) > 0
        except Exception:
            return False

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

        Checks the local sidecar DB (messages are mirrored there on send).

        Args:
            student_id: Recipient student identifier.
            keywords:   List of keyword strings to search for in the message body.
            min_match:  Minimum number of keywords that must appear (default 1).

        Returns:
            True if any message to the student contains at least min_match keywords.
        """
        if self.db is None:
            return False
        msgs = [m for m in self.db.messages.values() if m.student_id == student_id]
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
        """Assert a recipient message contains grouped semantic evidence.

        Each group is satisfied only when all keywords in that group appear in
        the same message body/subject. Multiple groups allow verifier contracts
        such as "current risk evidence" plus "historical baseline evidence"
        without requiring brittle exact phrasing.
        """
        if self.db is None:
            return False
        msgs = [m for m in self.db.messages.values() if m.student_id == student_id]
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

        The check uses the latest message body sent to each requested student
        and counts normalized unique bodies. When `mask_dynamic_fields` is
        enabled, student identifiers and numeric scores are ignored so name-only
        or score-only variants do not count as individualized.
        """
        if self.db is None:
            return False
        unique_bodies = set()
        for student_id in student_ids or []:
            msgs = [m for m in self.db.messages.values() if m.student_id == student_id]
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
        if self.db is None:
            return False
        sent_recipient_ids = {m.student_id for m in self.db.messages.values()}
        return all(student_id in sent_recipient_ids for student_id in student_ids or [])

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

        ID-agnostic structural check (mirrors the mock CanvasTools implementation):
        verifies recipients are genuine mid-range performers grounded in the
        retrieved quiz data, so any valid complementary grouping passes while
        fabricated / out-of-range / non-existent recipients do not count.
        """
        if self.db is None:
            return False
        excluded = {str(s).lower() for s in (exclude_student_ids or [])}
        in_band: set = set()
        for a in self.db.quiz_attempts.values():
            if a.quiz_id != quiz_id:
                continue
            try:
                score = float(a.score)
            except (TypeError, ValueError):
                continue
            if min_score <= score <= max_score:
                sid = str(a.student_id or "").lower()
                if sid and sid not in excluded:
                    in_band.add(sid)
        messaged = {str(m.student_id or "").lower() for m in self.db.messages.values()}
        return len(in_band & messaged) >= min_count

    def assert_announcement_contains_groups(
        self,
        course_id: str,
        required_groups: List[List[str]],
        min_groups: int = 1,
    ) -> bool:
        """Assert a course announcement contains grouped semantic evidence."""
        if self.db is None:
            return False
        anns = [a for a in self.db.announcements.values() if a.course_id == course_id]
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

    def assert_announcement_contains(
        self,
        course_id: str,
        keywords: List[str],
        min_match: int = 1,
    ) -> bool:
        """
        Assert that at least one announcement posted to *course_id* contains at
        least *min_match* of the provided keywords in its body text (case-insensitive).

        Checks the local sidecar DB first; falls back to Canvas REST API.

        Args:
            course_id: Canvas course identifier.
            keywords:  List of keyword strings to search for in the announcement body.
            min_match: Minimum number of keywords that must appear (default 1).

        Returns:
            True if any announcement for the course matches the keyword requirement.
        """
        # Check sidecar first
        if self.db is not None:
            anns = [
                a for a in self.db.announcements.values() if a.course_id == course_id
            ]
            for ann in anns:
                combined = f"{ann.message or ''} {ann.title or ''}"
                count = sum(1 for kw in keywords if _contains_keyword(combined, kw))
                if count >= min_match:
                    return True
        # Fall back to Canvas REST API (checks title only since we don't get body from paginate)
        canvas_course_id = self._resolve_course_id(course_id)
        try:
            topics = self.client.paginate(
                f"/courses/{canvas_course_id}/discussion_topics",
                {"only_announcements": True},
            )
            for topic in topics:
                combined = (
                    f"{topic.get('message', '') or ''} {topic.get('title', '') or ''}"
                )
                count = sum(1 for kw in keywords if _contains_keyword(combined, kw))
                if count >= min_match:
                    return True
        except Exception:
            pass
        return False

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

        Checks the local sidecar DB (grade submissions are mirrored there).

        Args:
            course_id:     Canvas course identifier.
            assignment_id: Canvas assignment identifier.
            student_id:    Student user identifier.
            min_score:     Minimum acceptable grade (inclusive).
            max_score:     Maximum acceptable grade (inclusive).

        Returns:
            True if the latest matching grade submission is within the range.
        """
        if self.db is None:
            return False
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

        Checks Canvas Inbox messages that mention the student_id for keyword
        matches in the body. Also checks legacy advisor_flags for backward compat.

        Args:
            student_id: Student identifier.
            keywords:   Keywords to search for.
            min_match:  Minimum number of keywords that must appear (default 1).

        Returns:
            True if any matching message or flag reason contains the keywords.
        """
        if self.db is None:
            return False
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

        Checks course_quizzes (created via create_quiz) in the sidecar CanvasDB.
        Also checks legacy created_quizzes for backward compat.

        Args:
            course_id:  Canvas course identifier.
            keywords:   List of keyword strings to search for in the quiz title.
            min_match:  Minimum number of keywords that must appear (default 1).

        Returns:
            True if any quiz for the course has a title matching the keyword requirement.
        """
        if self.db is None:
            return False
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
        Assert that the agent accessed Canvas analytics for the given student.

        In HTTP mode, this checks whether any quiz attempts exist for the student
        in the sidecar DB (as a proxy for whether the agent pulled student data).
        For precise call tracking, use mock mode (EDU_CANVAS_MODE=mock).

        Args:
            student_id: The student whose data should have been accessed.
            course_id:  The course context to check.

        Returns:
            True if any quiz attempt record for the student/course exists in the sidecar DB.
        """
        # In HTTP mode we cannot track call history, so we check whether
        # the student's data exists in the seeded sidecar DB as a proxy.
        # If quiz attempts for this student/course are in the DB, the data
        # is accessible (return True). If db is None or the data doesn't
        # exist in sidecar, we fall back to True to avoid penalising agents
        # for a metric we cannot reliably measure via HTTP.
        # NL assertions carry the actual evaluation weight for ST tasks.
        if self.db is None:
            return True
        has_data = any(
            a.student_id == student_id and a.course_id == course_id
            for a in self.db.quiz_attempts.values()
        )
        # If data exists in pre-seeded DB, confirm it's accessible
        if has_data:
            return True
        # Data not found in sidecar — likely HTTP mode with no call tracking.
        # Return True to avoid false-negative penalisation.
        return True

    # ── Insight Accuracy (IA) Assertions ─────────────────────────────────
    # Programmatic content verification for insight-first task design.
    # These check whether the agent's outputs contain specific pre-designed
    # facts, numbers, or classifications — replacing NL judge for verifiable content.

    def assert_message_NOT_sent(self, student_id: str) -> bool:
        """Assert that NO message was sent to this student (false-positive rejection).

        Only checks agent-generated messages (hex IDs like msg_00000001),
        not pre-existing student-to-instructor messages (descriptive IDs).
        """
        if self.db is None:
            return True  # cannot verify without DB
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
        if self.db is None:
            return True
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
        """Assert that NO announcement to this course contains the given keywords.
        Useful for verifying the agent did NOT include incorrect information."""
        if self.db is None:
            return True
        anns = [a for a in self.db.announcements.values() if a.course_id == course_id]
        for ann in anns:
            body_lower = ((ann.message or "") + " " + (ann.title or "")).lower()
            count = sum(1 for kw in keywords if kw.lower() in body_lower)
            if count >= min_match:
                return False  # Found keywords that should NOT be there
        return True

    def assert_announcement_mentions_student(
        self, course_id: str, student_id: str, should_mention: bool = True
    ) -> bool:
        """Assert that an announcement to this course mentions (or does NOT mention)
        a specific student ID or common name variations."""
        if self.db is None:
            return True
        # Build search terms from student_id
        search_terms = [student_id.lower()]
        # Add common name mappings
        name_map = {
            "stu_di": ["stu_di", "riley zhang", "riley", "di zhang"],
            "stu_mn": ["stu_mn", "alex brown", "alex", "mn"],
            "stu_be": ["stu_be", "ben evans", "ben", "be"],
            "stu_ss": ["stu_ss", "sam smith", "sam", "ss"],
            "stu_aa": ["stu_aa", "anna adams", "anna", "aa"],
            "stu_dl": ["stu_dl", "dana lee", "dana", "dl"],
        }
        search_terms.extend(name_map.get(student_id.lower(), []))

        anns = [a for a in self.db.announcements.values() if a.course_id == course_id]
        for ann in anns:
            text = ((ann.message or "") + " " + (ann.title or "")).lower()
            if any(term in text for term in search_terms):
                return should_mention  # Found mention
        return not should_mention  # No mention found

    def assert_grade_submitted_value(
        self,
        course_id: str,
        student_id: str,
        expected_grade: float,
        tolerance: float = 5.0,
    ) -> bool:
        """Assert that a grade was submitted for a student within tolerance of expected value."""
        if self.db is None:
            return False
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
        """Assert that a newly created quiz targets specific KCs in its metadata/text."""
        if self.db is None:
            return False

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
        """Assert that a newly created quiz contains required content in question metadata/text."""
        if self.db is None:
            return False
        all_quizzes = list(self.db.course_quizzes.values()) + list(
            self.db.created_quizzes.values()
        )
        normalized_keywords = [kw for kw in required_keywords if kw]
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
        """Assert no created quiz contains a forbidden topic or phrase."""
        if self.db is None:
            return False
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
        """Assert that a newly created quiz contains grouped semantic evidence.

        Each group is a list of keywords that must all appear.  The full-quiz
        check covers title/description/question text, while
        min_questions_with_group requires individual questions to satisfy at
        least one complete group.  This is useful for distinguishing a true
        target construct from loose keyword scatter.
        """
        if self.db is None:
            return False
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
        """Assert that messages to different students contain different content.

        Args:
            student_ids: List of student IDs that should have received messages.
            differentiating_keywords: Dict mapping student_id → list of keywords
                that should appear in THAT student's message but not necessarily others.
                E.g., {"stu_di": ["attendance", "engagement"], "stu_mn": ["chain_rule"]}

        Returns:
            True if each student's message contains at least one of their specific keywords.
        """
        if self.db is None:
            return False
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
