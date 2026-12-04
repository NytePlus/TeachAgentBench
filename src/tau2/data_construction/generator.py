"""Compatibility imports for the parallel data-construction generators."""

from .answer_generator import GeneratedProblem, StudentAnswerGenerator
from .client import DeepSeekClient
from .query_generator import StudentQueryGenerator

__all__ = [
    "DeepSeekClient",
    "GeneratedProblem",
    "StudentAnswerGenerator",
    "StudentQueryGenerator",
]
