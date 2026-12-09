"""Canonical learning-and-thinking traits for synthetic student profiles."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ConceptAcquisition = Literal["Relational", "Instrumental"]
InteractionExpectation = Literal["Guided_Regulated", "Efficiency_Externally_Driven"]
RepresentationOrientation = Literal["Semantic_Structural", "Syntactic_Surface"]
SearchStrategy = Literal[
    "Schema_Driven_Forward",
    "Means_Ends_Assisted_Forward",
    "Exploratory_Forward",
    "Pure_Means_Ends_Backward",
]

REPRESENTATION_ORIENTATIONS = {
    "Semantic_Structural",
    "Syntactic_Surface",
}
SEARCH_STRATEGIES = {
    "Schema_Driven_Forward",
    "Means_Ends_Assisted_Forward",
    "Exploratory_Forward",
    "Pure_Means_Ends_Backward",
}


class GlobalTraits(BaseModel):
    """Stable cross-task acquisition and interaction preferences."""

    model_config = ConfigDict(extra="forbid")
    concept_acquisition: ConceptAcquisition
    interaction_expectation: InteractionExpectation


class PrioritizedTraits(BaseModel):
    """Complete preference orders for task-dependent representations and searches."""

    model_config = ConfigDict(extra="forbid")
    representation_priority: list[RepresentationOrientation] = Field(
        min_length=2, max_length=2
    )
    search_strategy_priority: list[SearchStrategy] = Field(min_length=4, max_length=4)

    @field_validator("representation_priority")
    @classmethod
    def validate_representation_priority(cls, value):
        """Require a complete, duplicate-free ordering of both orientations."""
        if set(value) != REPRESENTATION_ORIENTATIONS:
            raise ValueError(
                "representation_priority must be a permutation of "
                f"{sorted(REPRESENTATION_ORIENTATIONS)}"
            )
        return value

    @field_validator("search_strategy_priority")
    @classmethod
    def validate_search_strategy_priority(cls, value):
        """Require a complete, duplicate-free ordering of all four strategies."""
        if set(value) != SEARCH_STRATEGIES:
            raise ValueError(
                "search_strategy_priority must be a permutation of "
                f"{sorted(SEARCH_STRATEGIES)}"
            )
        return value


class LearningTraits(BaseModel):
    """Four-dimensional trait profile from the supplied student-model design."""

    model_config = ConfigDict(extra="forbid")
    global_traits: GlobalTraits
    prioritized_traits: PrioritizedTraits


class TraitCatalog:
    """Validated descriptions used identically by generators and critics."""

    def __init__(self, data: dict):
        dimensions = data.get("dimensions")
        if not isinstance(dimensions, dict):
            raise ValueError("Trait catalog must contain dimensions")
        expected = {
            "concept_acquisition": {"Relational", "Instrumental"},
            "interaction_expectation": {
                "Guided_Regulated",
                "Efficiency_Externally_Driven",
            },
            "representation_priority": REPRESENTATION_ORIENTATIONS,
            "search_strategy_priority": SEARCH_STRATEGIES,
        }
        for dimension, values in expected.items():
            definitions = dimensions.get(dimension)
            if not isinstance(definitions, dict) or set(definitions) != values:
                raise ValueError(
                    f"Trait catalog {dimension} must define {sorted(values)}"
                )
            for value, definition in definitions.items():
                if not isinstance(definition, dict):
                    raise ValueError(f"Invalid trait definition: {dimension}.{value}")
                for language in ("zh", "en"):
                    localized = definition.get(language)
                    if not isinstance(localized, dict) or not all(
                        isinstance(localized.get(field), str)
                        and localized[field].strip()
                        for field in ("name", "description", "observable_behavior")
                    ):
                        raise ValueError(
                            f"Incomplete {language} trait definition: "
                            f"{dimension}.{value}"
                        )
        self.dimensions = dimensions

    def describe(self, traits: LearningTraits, language: Literal["zh", "en"]):
        """Return definitions in profile order, preserving fallback priorities."""
        items = []
        scalar_dimensions = [
            (
                "concept_acquisition",
                traits.global_traits.concept_acquisition,
            ),
            (
                "interaction_expectation",
                traits.global_traits.interaction_expectation,
            ),
        ]
        for dimension, value in scalar_dimensions:
            localized = self.dimensions[dimension][value][language]
            items.append(
                {
                    "dimension": dimension,
                    "value": value,
                    **localized,
                }
            )
        for dimension, values in (
            (
                "representation_priority",
                traits.prioritized_traits.representation_priority,
            ),
            (
                "search_strategy_priority",
                traits.prioritized_traits.search_strategy_priority,
            ),
        ):
            for priority, value in enumerate(values, start=1):
                localized = self.dimensions[dimension][value][language]
                items.append(
                    {
                        "dimension": dimension,
                        "value": value,
                        "priority": priority,
                        **localized,
                    }
                )
        return items


def load_trait_catalog(path: Path | None = None) -> TraitCatalog:
    """Load the canonical trait definitions, or an explicitly supplied catalog."""
    source = path or Path(__file__).with_name("config") / "student_traits.json"
    return TraitCatalog(json.loads(source.read_text(encoding="utf-8")))


def render_learning_traits(
    traits: LearningTraits,
    language: Literal["zh", "en"],
    catalog: TraitCatalog | None = None,
) -> str:
    """Render definitions without exposing raw scores or requiring JSON prompts."""
    described = (catalog or load_trait_catalog()).describe(traits, language)
    dimension_names = {
        "zh": {
            "concept_acquisition": "概念习得倾向",
            "interaction_expectation": "教学交互预期",
            "representation_priority": "问题表征倾向优先级",
            "search_strategy_priority": "解题搜索路径优先级",
        },
        "en": {
            "concept_acquisition": "Concept acquisition orientation",
            "interaction_expectation": "Interaction expectation",
            "representation_priority": "Problem representation priority",
            "search_strategy_priority": "Problem-solving search priority",
        },
    }[language]
    behavior_label = "可观察行为" if language == "zh" else "Observable behavior"
    grouped: dict[str, list[dict]] = {}
    for item in described:
        grouped.setdefault(item["dimension"], []).append(item)
    lines = []
    for dimension in (
        "concept_acquisition",
        "representation_priority",
        "search_strategy_priority",
        "interaction_expectation",
    ):
        items = grouped[dimension]
        lines.append(f"{dimension_names[dimension]}:")
        for item in items:
            priority = f"{item['priority']}. " if "priority" in item else ""
            lines.extend(
                [
                    f"    {priority}{item['value']} - {item['name']}",
                    f"        {item['description']}",
                    f"        {behavior_label}: {item['observable_behavior']}",
                ]
            )
    return "\n".join(lines)
