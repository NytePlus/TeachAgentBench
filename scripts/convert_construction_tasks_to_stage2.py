#!/usr/bin/env python3
"""Convert construction collections to Stage 2 tasks and omit null fields."""

import argparse
import json
from pathlib import Path

from tau2.data_construction import convert_dataset_tasks_to_stage2


def main() -> None:
    """Convert a local candidate or published dataset checkout in place."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary = convert_dataset_tasks_to_stage2(args.root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
