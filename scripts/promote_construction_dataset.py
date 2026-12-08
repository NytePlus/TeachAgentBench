#!/usr/bin/env python3
"""Promote validated construction records into the published HF dataset checkout."""

import argparse
import json
from pathlib import Path

from tau2.data_construction import promote_construction_dataset


def main() -> None:
    """Copy only normalized candidates and their referenced audit evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/constructions"))
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("data/tau2/domains/edu_agent"),
    )
    parser.add_argument("--dataset-version", required=True)
    args = parser.parse_args()
    summary = promote_construction_dataset(
        args.source,
        args.target,
        dataset_version=args.dataset_version,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
