"""Generate any supported teacher artifact or student opening-query scenario."""

import argparse
import json
from pathlib import Path

from tau2.data_construction import (
    DEFAULT_DATA_CONSTRUCTION_MODEL,
    EDUCATION_REQUEST_ADAPTER,
    DeepSeekClient,
    EducationDataGenerator,
    generate_evaluation_criteria,
    load_ability_catalog,
    save_failure_to_dataset,
    save_generation_to_dataset,
)

DATASET_ROOT = Path("data/constructions")


def main():
    """Validate one discriminated request and save all audited artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument(
        "--record-id",
        required=True,
        help="Unique candidate ID; output is packaged under data/constructions",
    )
    parser.add_argument("--abilities", type=Path)
    parser.add_argument(
        "--environment",
        type=Path,
        default=DATASET_ROOT / "fixtures/mock_lms/environment_db.json",
        help="Mock LMS fixture used by teacher-side student lookup tools",
    )
    parser.add_argument("--model", default=DEFAULT_DATA_CONSTRUCTION_MODEL)
    args = parser.parse_args()
    request = EDUCATION_REQUEST_ADAPTER.validate_json(args.request.read_text())
    client = DeepSeekClient(model=args.model)
    generator = EducationDataGenerator(
        client=client,
        catalog=load_ability_catalog(args.abilities),
        environment_db=(
            json.loads(args.environment.read_text(encoding="utf-8"))
            if request.scenario.startswith("teacher_")
            else None
        ),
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
    print(
        result["query"]
        if "query" in result
        else json.dumps(result["artifact"], ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
