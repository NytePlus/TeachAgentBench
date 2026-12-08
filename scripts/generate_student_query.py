"""Generate a student query from scores, structured traits and a task."""

import argparse
from pathlib import Path

from tau2.data_construction import (
    DEFAULT_DATA_CONSTRUCTION_MODEL,
    DeepSeekClient,
    StudentQueryGenerator,
    StudentQueryRequest,
    load_ability_catalog,
)
from tau2.data_construction.transcripts import save_generation


def main():
    """Read one profile/task request and save the generated query plus audit data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON output; also writes a same-name .txt conversation",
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
        parser.error("Output already exists; use a new path")
    request = StudentQueryRequest.model_validate_json(args.request.read_text())
    client = DeepSeekClient(model=args.model)
    generator = StudentQueryGenerator(
        client=client,
        catalog=load_ability_catalog(args.abilities),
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
    print(result["query"])


if __name__ == "__main__":
    main()
