"""Shared result construction for independently callable generators."""

from datetime import datetime, timezone

from pydantic import BaseModel


def build_generation_record(
    *, request: BaseModel, calls: list[dict], start: int, **generated
) -> dict:
    """Build one versioned result while recording only this generation's calls."""
    return {
        "schema_version": "1.4",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "request": request.model_dump(mode="json", exclude_none=True),
        **generated,
        "api_calls": calls[start:],
    }
