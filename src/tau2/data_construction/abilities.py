"""Validated reader for the A1–A12 ability configuration."""

from importlib.resources import files
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

ABILITY_SCORE_LABELS = {
    1: "very weak",
    2: "weak",
    3: "moderate",
    4: "strong",
    5: "very strong",
}


def ability_score_label(score: int) -> str:
    """Convert an audited numeric ability score to its model-facing level."""
    try:
        return ABILITY_SCORE_LABELS[score]
    except KeyError as exc:
        raise ValueError(f"Ability score must be from 1 to 5: {score}") from exc


class Ability(BaseModel):
    """One ability definition and its observable simulation anchors."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^A(?:[1-9]|1[0-2])$")
    domain_id: str
    domain_name: str
    name_zh: str
    name_en: str
    description: str
    reference_labels: list[str]
    present_behavior: str
    absent_behavior: str
    diagnostic_signal: str | None = None
    example: str | None = None


class AbilityCatalog(BaseModel):
    """Complete catalog with unique, stable ability IDs."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str
    source: str
    abilities: list[Ability]

    @model_validator(mode="after")
    def validate_catalog(self):
        """Reject missing, duplicate, or unsupported definitions."""
        ids = [a.id for a in self.abilities]
        if (
            self.schema_version != "1.0"
            or len(ids) != 12
            or set(ids) != {f"A{i}" for i in range(1, 13)}
        ):
            raise ValueError("Catalog must contain exactly A1–A12 under schema 1.0")
        return self

    def get(self, ability_id: str) -> Ability:
        """Look up an ability without silently accepting unknown IDs."""
        for ability in self.abilities:
            if ability.id == ability_id:
                return ability
        raise ValueError(f"Unknown ability: {ability_id}")

    def describe_profile(self, profile: dict[str, StrictBool]) -> list[dict]:
        """Expand only supplied states; omitted abilities stay unspecified."""
        result = []
        for key, present in profile.items():
            ability = self.get(key)
            if type(present) is not bool:
                raise ValueError(f"Ability state must be a boolean: {key}")
            result.append(
                {
                    "id": key,
                    "name": ability.name_zh,
                    "description": ability.description,
                    "possessed": present,
                    "behavior": ability.present_behavior
                    if present
                    else ability.absent_behavior,
                }
            )
        return result


def load_ability_catalog(path: str | Path | None = None) -> AbilityCatalog:
    """Read bundled definitions or a caller-provided JSON catalog."""
    text = (
        Path(path).read_text(encoding="utf-8")
        if path
        else files("tau2.data_construction")
        .joinpath("config/student_abilities.json")
        .read_text(encoding="utf-8")
    )
    return AbilityCatalog.model_validate_json(text)
