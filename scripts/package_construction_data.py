#!/usr/bin/env python3
"""Normalize loose historical construction outputs into the dataset package."""

import argparse
import json
from pathlib import Path

from tau2.data_construction import (
    convert_dataset_tasks_to_stage2,
    migrate_legacy_constructions,
    validate_construction_dataset,
)


def main() -> None:
    """Migrate the fixed local construction root without touching simulations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/constructions"),
        help="Construction dataset root (default: data/constructions)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate an existing package without moving or rewriting files",
    )
    mode.add_argument(
        "--convert-stage2",
        action="store_true",
        help="Convert existing collections and clean Stage 2 tasks in the given dataset",
    )
    args = parser.parse_args()
    if args.validate_only:
        summary = validate_construction_dataset(args.root)
    elif args.convert_stage2:
        summary = convert_dataset_tasks_to_stage2(args.root)
    else:
        summary = migrate_legacy_constructions(args.root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
