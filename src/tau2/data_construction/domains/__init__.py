"""Student-model dimensions and their validated catalogs."""

from .abilities import AbilityCatalog, load_ability_catalog
from .knowledge import KnowledgeCatalog, load_knowledge_catalog
from .tasks import EducationTaskCatalog, load_education_task_catalog
from .traits import LearningTraits, TraitCatalog, load_trait_catalog

__all__ = [
    "AbilityCatalog",
    "EducationTaskCatalog",
    "KnowledgeCatalog",
    "LearningTraits",
    "TraitCatalog",
    "load_ability_catalog",
    "load_education_task_catalog",
    "load_knowledge_catalog",
    "load_trait_catalog",
]
