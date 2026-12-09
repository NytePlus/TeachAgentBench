"""Compatibility imports for the parallel data-construction generators."""

from .answer_generator import GeneratedProblem, StudentAnswerGenerator
from .client import DEFAULT_DATA_CONSTRUCTION_MODEL, DeepSeekClient
from .query_generator import StudentQueryGenerator

__all__ = [
    "DEFAULT_DATA_CONSTRUCTION_MODEL",
    "DeepSeekClient",
    "GeneratedProblem",
    "StudentAnswerGenerator",
    "StudentQueryGenerator",
]
