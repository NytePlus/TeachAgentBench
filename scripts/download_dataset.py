#!/usr/bin/env python3
"""Download and validate a pinned Hugging Face dataset snapshot."""

import argparse
import json
from pathlib import Path

from tau2.domains.edu_agent.dataset import DEFAULT_REPO_ID, download_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", required=True, help="Full HF commit SHA")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = download_dataset(args.repo_id, args.revision, args.output)
    print(
        json.dumps(
            {"path": str(path), "repo_id": args.repo_id, "revision": args.revision}
        )
    )


if __name__ == "__main__":
    main()
