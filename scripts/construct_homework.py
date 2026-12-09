#!/usr/bin/env python3
"""Seed mock Canvas homework and submissions in the construction fixture."""

import argparse
import json
from pathlib import Path

from tau2.data_construction.modules.formal_dataset import seed_canvas_homework
from tau2.data_construction.modules.student_constructor import _atomic_write_json


def main() -> None:
    """Create a grading pool for the simulated students already in the fixture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment",
        type=Path,
        default=Path("data/constructions/fixtures/mock_lms/environment_db.json"),
    )
    parser.add_argument(
        "--source", type=Path, help="Read a fixture into a new output path"
    )
    parser.add_argument("--count", type=int, default=3, help="Assignments per course")
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    if args.source is not None and args.environment.exists():
        parser.error("--source requires a new --environment path")
    database = json.loads((args.source or args.environment).read_bytes())
    submissions = seed_canvas_homework(database, count=args.count, seed=args.seed)
    _atomic_write_json(args.environment, database)
    print(f"{args.environment}: added {submissions} submissions")


if __name__ == "__main__":
    main()
