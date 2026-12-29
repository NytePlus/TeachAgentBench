"""Check real Canvas request payloads without sending any network traffic."""

from unittest.mock import Mock

import pytest

from tau2.domains.canvas_tutoring.data_model import CanvasDB
from tau2.domains.edu_agent.tools.canvas_http_tools import CanvasHTTPTools


def test_mixed_quiz_payloads_and_local_mirror():
    client = Mock()
    client.post.return_value = {"id": 42}
    db = CanvasDB()
    tools = CanvasHTTPTools(client, db)
    questions = [
        {"text": "选择", "choices": {"A": "a", "B": "b"}, "correct_choice": "B"},
        {
            "text": "填空",
            "question_type": "short_answer_question",
            "reference_answer": "2",
            "points_possible": 0,
        },
        {
            "text": "证明",
            "question_type": "essay_question",
            "reference_answer": "private",
            "points_possible": None,
        },
    ]
    tools.create_quiz("course", "Mixed", questions)
    sent = [call.args[1]["question"] for call in client.post.call_args_list[1:]]
    stored = db.course_quizzes["42"].questions
    expected = ["multiple_choice_question", "short_answer_question", "essay_question"]
    assert [q["question_type"] for q in sent] == expected
    assert [q.question_type for q in stored] == expected
    assert [q["points_possible"] for q in sent] == [1, 0, 1]
    assert [a["weight"] for a in sent[0]["answers"]] == [0, 100]
    assert sent[1]["answers"] == [{"text": "2", "weight": 100}]
    assert sent[2]["answers"] == []
    assert "private" not in str(sent)
    assert stored[1].correct_choice is None
    assert stored[2].choices == {}


def test_unkeyed_choice_does_not_create_partial_quiz():
    client = Mock()
    with pytest.raises(ValueError, match="keyed"):
        CanvasHTTPTools(client, CanvasDB()).create_quiz(
            "c", "Quiz", [{"choices": {"A": "a"}}]
        )
    client.post.assert_not_called()


def test_history_requested_for_individual_and_list_reads():
    client = Mock()
    tools = CanvasHTTPTools(client, CanvasDB())
    tools.get_submissions("c", "a")
    tools._get_student_submission("c", "a", "s")
    for method in (client.get, client.paginate):
        assert "submission_history" in method.call_args.args[1]["include[]"]
