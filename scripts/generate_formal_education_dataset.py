#!/usr/bin/env python3
"""Generate one accepted record for every formal education construction scenario."""

import argparse
import json
from pathlib import Path

from tau2.data_construction import (
    DEFAULT_DATA_CONSTRUCTION_MODEL,
    DeepSeekClient,
    EducationDataGenerator,
    build_formal_requests,
    generate_evaluation_criteria,
    save_failure_to_dataset,
    save_generation_to_dataset,
    validate_construction_dataset,
)


def main() -> None:
    """Generate the formal scenario matrix, optionally requiring critic alignment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment",
        type=Path,
        default=Path("data/constructions/fixtures/mock_lms/environment_db.json"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("data/constructions"))
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--record-prefix", default="formal-20261208")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_DATA_CONSTRUCTION_MODEL)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip scenario records already present in the output dataset",
    )
    parser.add_argument(
        "--with-critics",
        action="store_true",
        help=(
            "Run and require critics for student queries; teacher construction only "
            "produces opening queries"
        ),
    )
    args = parser.parse_args()
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")
    database = json.loads(args.environment.read_text(encoding="utf-8"))
    requests = build_formal_requests(database, seed=args.seed)
    existing_ids = set()
    for path in (args.output_root / "tasks").glob("*.json"):
        existing_ids.update(
            item["id"] for item in json.loads(path.read_text(encoding="utf-8"))
        )
    accepted = []
    for scenario, student_id, request in requests:
        record_id = f"{args.record_prefix}-{scenario.replace('_', '-')}"
        if args.resume and record_id in existing_ids:
            accepted.append(
                {
                    "record_id": record_id,
                    "scenario": scenario,
                    "student_id": student_id,
                    "attempt": 0,
                    "resumed": True,
                }
            )
            continue
        for attempt in range(1, args.max_attempts + 1):
            client = DeepSeekClient(model=args.model)
            generator = EducationDataGenerator(
                client,
                run_critics=args.with_critics,
            )
            try:
                result = generator.generate(request)
                critics = result.get("critics")
                if (
                    args.with_critics
                    and critics is not None
                    and critics["overall_verdict"] != "aligned"
                ):
                    raise ValueError("Critic rejected generated record as misaligned")
                result = generate_evaluation_criteria(client, result)
                save_generation_to_dataset(result, args.output_root, record_id)
            except Exception as exc:
                failure_id = f"{record_id}-attempt-{attempt}"
                failure_result = (
                    args.output_root
                    / "artifacts"
                    / "failures"
                    / failure_id
                    / "result.json"
                )
                suffix = 2
                while failure_result.exists():
                    failure_id = f"{record_id}-attempt-{attempt}-run-{suffix}"
                    failure_result = (
                        args.output_root
                        / "artifacts"
                        / "failures"
                        / failure_id
                        / "result.json"
                    )
                    suffix += 1
                save_failure_to_dataset(
                    {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "request": request.model_dump(),
                        "api_calls": client.calls,
                    },
                    args.output_root,
                    failure_id,
                )
                if attempt == args.max_attempts:
                    raise RuntimeError(
                        f"Could not produce a valid record for {scenario}"
                    ) from exc
                continue
            accepted.append(
                {
                    "record_id": record_id,
                    "scenario": scenario,
                    "student_id": student_id,
                    "attempt": attempt,
                }
            )
            break
    validation = validate_construction_dataset(args.output_root)
    print(
        json.dumps(
            {"accepted": accepted, "validation": validation},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
