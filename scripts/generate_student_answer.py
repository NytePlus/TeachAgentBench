"""Generate student work: python scripts/generate_student_answer.py --help."""

import argparse
import os
from pathlib import Path

from tau2.data_construction import (
    DEFAULT_DATA_CONSTRUCTION_MODEL,
    DeepSeekClient,
    SolveRequest,
    StudentAnswerGenerator,
    load_ability_catalog,
)
from tau2.data_construction.questions import CanvasQuestionBank, LocalQuestionBank
from tau2.data_construction.transcripts import save_generation


def main():
    """Read a JSON request and persist actual API-generated data, including failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--request",
        type=Path,
        required=True,
        help="JSON: knowledge_point OR question_id, knowledge_known, abilities {A7:false,...}; optional quiz_id/course_id",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON output; also writes a same-name .txt conversation",
    )
    parser.add_argument(
        "--bank",
        type=Path,
        default=Path(
            "data/tau2/domains/edu_agent/fixtures/mock_lms/environment_db.json"
        ),
    )
    parser.add_argument("--allow-drafts", action="store_true")
    parser.add_argument(
        "--canvas-url",
        help="Use live Canvas Classic Quizzes; requires CANVAS_API_TOKEN and course/quiz IDs",
    )
    parser.add_argument("--abilities", type=Path)
    parser.add_argument("--model", default=DEFAULT_DATA_CONSTRUCTION_MODEL)
    args = parser.parse_args()
    if args.output.suffix == ".txt":
        parser.error("--output must name a JSON file, not a TXT file")
    if any(
        path.exists()
        for path in [
            args.output,
            args.output.with_suffix(".txt"),
            args.output.with_suffix(".critics.txt"),
        ]
    ):
        parser.error(
            "Output already exists; use a new path to preserve previous results"
        )
    request = SolveRequest.model_validate_json(args.request.read_text())
    bank = None
    if request.question_id:
        bank = (
            CanvasQuestionBank(args.canvas_url, os.environ["CANVAS_API_TOKEN"])
            if args.canvas_url
            else LocalQuestionBank(args.bank, args.allow_drafts)
        )
    client = DeepSeekClient(model=args.model)
    generator = StudentAnswerGenerator(
        client, bank, load_ability_catalog(args.abilities)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = generator.generate(request)
    except Exception as exc:
        save_generation(
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "request": request.model_dump(),
                "api_calls": client.calls,
            },
            args.output,
        )
        raise
    save_generation(result, args.output)
    print(result["answer"])


if __name__ == "__main__":
    main()
