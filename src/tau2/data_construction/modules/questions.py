"""Read answer-free statements from the local bank or Canvas Classic Quizzes."""

import json
import re
from pathlib import Path
from urllib.parse import quote

import httpx

from .models import Question, SolveRequest


def check_statement(text: str, assets: list | None = None) -> None:
    """Reject obvious missing media and embedded answers; not a full content audit."""
    if assets or re.search(r"<img|!\[|参考答案|正确答案|答案[:：]|解答[:：]", text):
        raise ValueError("Question needs media or answer-contamination review")


class LocalQuestionBank:
    """Resolve imported Canvas-compatible IDs without exposing reference answers."""

    def __init__(self, path: str | Path, allow_drafts: bool = False):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text())
        self.allow_drafts = allow_drafts

    def get(self, request: SolveRequest) -> Question:
        """Require an unambiguous question and explicitly acknowledge draft imports."""
        matches = []
        for quiz in self.data["quiz_records"].values():
            if request.quiz_id and quiz["quiz_id"] != request.quiz_id:
                continue
            if request.course_id and quiz["course_id"] != request.course_id:
                continue
            for question in quiz["questions"]:
                if str(question["question_id"]) == request.question_id:
                    matches.append((quiz, question))
        if len(matches) != 1:
            raise ValueError(
                f"Expected one question, found {len(matches)}; specify quiz/course"
            )
        quiz, item = matches[0]
        if item.get("review_status") != "reviewed" and not self.allow_drafts:
            raise ValueError(
                "Unreviewed import: explicitly enable allow_drafts after checking source"
            )
        check_statement(item["text"], item.get("assets"))
        for choice in item.get("choices", {}).values():
            check_statement(choice)
        return Question(
            question_id=item["question_id"],
            text=item["text"],
            choices=item.get("choices", {}),
            knowledge_point=item.get("kc"),
            source={
                "kind": "local_canvas_bank",
                "path": str(self.path),
                "quiz_id": quiz["quiz_id"],
                "title": quiz["title"],
                "source_document": quiz.get("source_document"),
                "source_number": item.get("source_number"),
                "review_status": item.get("review_status"),
            },
        )


class CanvasQuestionBank:
    """Read a Classic Quiz question from Canvas using a scoped bearer token."""

    def __init__(self, base_url: str, token: str, client=None):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.client = client or httpx.Client(timeout=30)

    def get(self, request: SolveRequest) -> Question:
        """Fetch a single question; never include answer scores or comments."""
        if not request.course_id or not request.quiz_id:
            raise ValueError("Canvas requires course_id and quiz_id")
        course, quiz, question = [
            quote(str(x), safe="")
            for x in (request.course_id, request.quiz_id, request.question_id)
        ]
        response = self.client.get(
            f"{self.base_url}/api/v1/courses/{course}/quizzes/{quiz}/questions/{question}",
            headers={"Authorization": f"Bearer {self.token}"},
        )
        response.raise_for_status()
        item = response.json()
        check_statement(item["question_text"])
        choices = {
            str(a["id"]): a.get("html") or a.get("text", "")
            for a in item.get("answers", [])
        }
        for text in choices.values():
            check_statement(text)
        return Question(
            question_id=str(item["id"]),
            text=item["question_text"],
            choices=choices,
            source={
                "kind": "canvas_classic_quiz",
                "course_id": request.course_id,
                "quiz_id": request.quiz_id,
            },
        )
