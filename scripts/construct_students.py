#!/usr/bin/env python3
"""Construct rule-based students directly in a Mock LMS environment database."""

import argparse
import json
from pathlib import Path

from tau2.data_construction import write_students_to_environment


def main() -> None:
    """Write reproducible student profiles and print their IDs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment",
        type=Path,
        default=Path("data/constructions/fixtures/mock_lms/environment_db.json"),
    )
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--id-prefix", default="synthetic_gaoyi1")
    args = parser.parse_args()
    students = write_students_to_environment(
        args.environment,
        count=args.count,
        seed=args.seed,
        id_prefix=args.id_prefix,
    )
    print(
        json.dumps(
            {
                "environment": str(args.environment),
                "student_ids": [student.student_id for student in students],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
