"""Generate a student query from scores, structured traits and a task."""

import argparse
from pathlib import Path

from tau2.data_construction import (
    DEFAULT_DATA_CONSTRUCTION_MODEL,
    DeepSeekClient,
    StudentQueryGenerator,
    StudentQueryRequest,
    generate_evaluation_criteria,
    load_ability_catalog,
    save_failure_to_dataset,
    save_generation_to_dataset,
)

DATASET_ROOT = Path("data/constructions")


def main():
    """Read one profile/task request and save the generated query plus audit data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument(
        "--record-id",
        required=True,
        help="Unique candidate ID; output is packaged under data/constructions",
    )
    parser.add_argument("--abilities", type=Path)
    parser.add_argument("--model", default=DEFAULT_DATA_CONSTRUCTION_MODEL)
    args = parser.parse_args()
    request = StudentQueryRequest.model_validate_json(args.request.read_text())
    client = DeepSeekClient(model=args.model)
    generator = StudentQueryGenerator(
        client=client,
        catalog=load_ability_catalog(args.abilities),
    )
    try:
        result = generate_evaluation_criteria(client, generator.generate(request))
    except Exception as exc:
        save_failure_to_dataset(
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "request": request.model_dump(),
                "api_calls": client.calls,
            },
            DATASET_ROOT,
            args.record_id,
        )
        raise
    save_generation_to_dataset(result, DATASET_ROOT, args.record_id)
    print(result["query"])


if __name__ == "__main__":
    main()
