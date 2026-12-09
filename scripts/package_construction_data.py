#!/usr/bin/env python3
"""Normalize loose historical construction outputs into the dataset package."""

import argparse
import json
from pathlib import Path

from tau2.data_construction import (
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
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate an existing package without moving or rewriting files",
    )
    args = parser.parse_args()
    summary = (
        validate_construction_dataset(args.root)
        if args.validate_only
        else migrate_legacy_constructions(args.root)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
