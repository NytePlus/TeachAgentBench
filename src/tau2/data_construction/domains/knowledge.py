"""Validated knowledge-point catalog for the construction curriculum."""

from importlib.resources import files
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class KnowledgePoint(BaseModel):
    """One stable curriculum knowledge point."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^K\d{2}$")
    name: str = Field(min_length=1)


class KnowledgeCatalog(BaseModel):
    """Canonical knowledge namespace for one curriculum scope."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str
    curriculum: str
    semester: str
    knowledge_points: list[KnowledgePoint] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_catalog(self):
        """Reject duplicate IDs or names and unsupported schema versions."""
        ids = [item.id for item in self.knowledge_points]
        names = [item.name for item in self.knowledge_points]
        if self.schema_version != "1.0":
            raise ValueError("Knowledge catalog must use schema 1.0")
        if len(ids) != len(set(ids)) or len(names) != len(set(names)):
            raise ValueError("Knowledge catalog IDs and names must be unique")
        return self

    @property
    def names(self) -> set[str]:
        """Return the configured canonical names."""
        return {item.name for item in self.knowledge_points}

    def validate_names(self, names: set[str]) -> None:
        """Reject imported knowledge labels outside the configured namespace."""
        unknown = sorted(names - self.names)
        if unknown:
            raise ValueError(
                "Unknown configured knowledge points: " + ", ".join(unknown)
            )


def load_knowledge_catalog(path: str | Path | None = None) -> KnowledgeCatalog:
    """Load the bundled curriculum catalog or an explicit replacement."""
    text = (
        Path(path).read_text(encoding="utf-8")
        if path
        else files("tau2.data_construction.domains")
        .joinpath("config/knowledge_points.json")
        .read_text(encoding="utf-8")
    )
    return KnowledgeCatalog.model_validate_json(text)
