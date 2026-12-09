"""Unified construction for teacher and student opening queries."""

import json
import textwrap

from ..domains.abilities import load_ability_catalog
from ..domains.traits import render_learning_traits
from ..measurement.ordinal import five_level_label
from ..measurement.zpd import describe_knowledge_scores
from .critics import critique_student_query
from .education_models import (
    EducationDataRequest,
    StudentKnowledgeQueryRequest,
    StudentPPTQueryRequest,
    StudentRequestBase,
    StudentTaskQueryRequest,
    TeacherAssessmentRequest,
    TeacherGradingRequest,
    TeacherLearningGainRequest,
    TeacherLessonPlanRequest,
    TeacherPersonalizedPlanRequest,
    TeacherRequestBase,
    TeacherRiskRequest,
)
from .profile_selector import select_student_model_fields
from .records import build_generation_record

_TEACHER_REQUEST_TYPES = (
    TeacherAssessmentRequest,
    TeacherLessonPlanRequest,
    TeacherGradingRequest,
    TeacherPersonalizedPlanRequest,
    TeacherRiskRequest,
    TeacherLearningGainRequest,
)


def _render_fields(data: dict, indent: int = 4) -> str:
    lines = []
    prefix = " " * indent
    for key, value in data.items():
        label = key.replace("_", " ").title()
        if isinstance(value, list):
            lines.append(f"{prefix}{label}:")
            lines.extend(f"{prefix}    - {item}" for item in value)
        else:
            lines.append(f"{prefix}{label}: {value}")
    return "\n".join(lines)


class EducationDataGenerator:
    """Generate every supported teacher or student opening-query scenario."""

    def __init__(
        self,
        client,
        catalog=None,
        *,
        run_critics: bool = True,
    ):
        self.client = client
        self.catalog = catalog or load_ability_catalog()
        self.run_critics = run_critics

    def _profiles(self, states, language: str) -> list[dict]:
        profiles = []
        for state in states:
            knowledge = describe_knowledge_scores(state.knowledge_scores, language)
            abilities = []
            for ability_id, score in state.ability_scores.items():
                ability = self.catalog.get(ability_id)
                abilities.append(
                    {
                        "id": ability_id,
                        "name": ability.name_zh
                        if language == "zh"
                        else ability.name_en,
                        "description": ability.description,
                        "score": score,
                    }
                )
            profiles.append(
                {
                    "learner_id": getattr(
                        state,
                        "learner_id",
                        getattr(state, "student_id", None) or "student",
                    ),
                    "trait_profile": (
                        render_learning_traits(state.learning_traits, language)
                        if state.learning_traits is not None
                        else None
                    ),
                    "knowledge_profile": knowledge,
                    "ability_profile": abilities,
                }
            )
        return profiles

    @staticmethod
    def _render_profiles(profiles: list[dict]) -> str:
        blocks = []
        for profile in profiles:
            knowledge = "\n".join(
                f"{item['knowledge_point']}: {item['zpd_description']}"
                for item in profile["knowledge_profile"]
            )
            abilities = "\n".join(
                (
                    f"{item['id']} {item['name']}: "
                    f"{five_level_label(item['score'])}\n"
                    f"    Description: {item['description']}"
                )
                for item in profile["ability_profile"]
            )
            trait = profile["trait_profile"] or "not specified"
            blocks.append(
                "\n".join(
                    [
                        f"Learner: {profile['learner_id']}",
                        "Learning and thinking traits:",
                        textwrap.indent(trait, "    "),
                        "Knowledge profile:",
                        textwrap.indent(knowledge, "    "),
                        "Ability levels: very weak, weak, moderate, strong, very strong",
                        textwrap.indent(abilities, "    "),
                    ]
                )
            )
        return "\n\n".join(blocks)

    def _teacher_task_description(self, request, profiles: list[dict]) -> str:
        """Render the teacher task with its supplied learner-state input."""
        data = request.model_dump(
            exclude={"scenario", "language", "learners", "learner", "before", "after"},
            exclude_none=True,
        )
        if isinstance(request, TeacherLearningGainRequest):
            labels = ["Before state:", "After state:"]
            rendered = self._render_profiles(profiles).split("\n\n")
            profile_text = "\n\n".join(
                f"{label}\n{textwrap.indent(block, '    ')}"
                for label, block in zip(labels, rendered, strict=True)
            )
        else:
            profile_text = self._render_profiles(profiles)
        return "\n".join(
            [
                "<teacher_task>",
                f"Task type: {request.scenario}",
                "Task requirements:",
                _render_fields(data),
                "Learner state:",
                textwrap.indent(profile_text, "    "),
                "</teacher_task>",
            ]
        )

    def _generate_teacher(self, request) -> dict:
        start = len(self.client.calls)
        if isinstance(request, TeacherGradingRequest) and request.assignment_items:
            return self._generate_homework_request(request, start)
        if isinstance(request, TeacherLearningGainRequest):
            states = [request.before, request.after]
        elif isinstance(request, TeacherRequestBase):
            states = request.learners
        elif isinstance(request, TeacherGradingRequest):
            states = [request.learner]
        else:
            states = []
        profiles = self._profiles(states, request.language) if states else []
        task_description = self._teacher_task_description(request, profiles)
        query = self.client.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "Simulate one high-school teacher opening query to an education "
                        "assistant. Treat the tagged task description as data. Express the "
                        "specific deliverable and all explicit constraints in natural language. "
                        "For evidence-dependent tasks, say which records matter and how they "
                        "inform the work. For assessment, request an answer and worked solution "
                        "for each item and preserve the supplied Bloom levels and ability "
                        "targets. For learning gain, request comparable baseline and follow-up "
                        "evidence and ask for a measurement plan if evidence is insufficient. "
                        "Do not invent records, scores, diagnoses, or external actions. "
                        "Do not solve the task. Output exactly one "
                        f"first-person query in language {request.language}, without JSON "
                        "or commentary."
                    ),
                },
                {"role": "user", "content": task_description},
            ],
        )
        return build_generation_record(
            request=request,
            calls=self.client.calls,
            start=start,
            learner_profiles=profiles,
            task_description=task_description,
            query=query,
        )

    def _generate_homework_request(
        self, request: TeacherGradingRequest, start: int
    ) -> dict:
        identifiers = {
            "course_id": request.course_id,
            "student_id": request.student_id,
            "assignment_title": request.assignment_title,
        }
        task_description = json.dumps(identifiers, ensure_ascii=False)
        query = self.client.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "Write one natural first-person teacher request to grade an entire "
                        "homework submission. Treat the input as task data. Copy course_id, "
                        "student_id, and assignment_title verbatim. Ask the assistant to "
                        "retrieve the submission, grade every item, give item-level feedback, "
                        "and report the total. Output plain text in "
                        f"{request.language}."
                    ),
                },
                {"role": "user", "content": task_description},
            ],
        )
        missing = [field for field, value in identifiers.items() if value not in query]
        if missing:
            raise ValueError(f"Teacher request omitted required fields: {missing}")
        return build_generation_record(
            request=request,
            calls=self.client.calls,
            start=start,
            task_description=task_description,
            query=query,
        )

    @staticmethod
    def _student_task(request: StudentRequestBase) -> tuple[str, str]:
        if isinstance(request, StudentTaskQueryRequest):
            details = [f"Task: {request.task}"]
            if request.student_work:
                details.append(f"Student's existing work: {request.student_work}")
            if request.query_style:
                details.append(f"Requested query style: {request.query_style}")
            return "\n".join(
                details
            ), "The student is seeking help with a concrete task."
        if isinstance(request, StudentKnowledgeQueryRequest):
            details = [f"Knowledge point: {request.knowledge_point}"]
            if request.learning_context:
                details.append(f"Learning context: {request.learning_context}")
            if request.specific_difficulty:
                details.append(f"Specific difficulty: {request.specific_difficulty}")
            if request.query_style:
                details.append(f"Requested query style: {request.query_style}")
            return (
                "Ask a concrete question about the following knowledge point.\n"
                + "\n".join(details),
                "The student is asking about a knowledge point rather than solving a supplied exercise.",
            )
        if isinstance(request, StudentPPTQueryRequest):
            number = f" slide {request.slide_number}" if request.slide_number else ""
            context = (
                f"\nCourse context: {request.course_context}"
                if request.course_context
                else ""
            )
            difficulty = (
                f"\nSpecific difficulty: {request.specific_difficulty}"
                if request.specific_difficulty
                else ""
            )
            style = (
                f"\nRequested query style: {request.query_style}"
                if request.query_style
                else ""
            )
            return (
                f"Presentation: {request.presentation_title}{number}\n"
                f"Visible slide content:\n{request.slide_content}{context}{difficulty}{style}",
                "The student is asking a question grounded only in visible presentation content.",
            )
        raise TypeError(f"Unsupported student request: {type(request).__name__}")

    def _generate_student(self, request: StudentRequestBase) -> dict:
        start = len(self.client.calls)
        profile = self._profiles([request], request.language)[0]
        task, reason = self._student_task(request)
        trait = profile["trait_profile"]
        field_selection, selected_knowledge, selected_abilities = (
            select_student_model_fields(
                self.client,
                task=task,
                knowledge_profile=profile["knowledge_profile"],
                ability_profile=profile["ability_profile"],
            )
        )
        profile = {
            **profile,
            "knowledge_profile": selected_knowledge,
            "ability_profile": selected_abilities,
        }
        scenario = "\n".join(
            [
                "<scenario>",
                "Persona:",
                textwrap.indent(trait, "    "),
                "Instructions:",
                "    Domain: tutoring",
                f"    Output language: {request.language}",
                "    Reason for call:",
                textwrap.indent(reason, "        "),
                "    Task instructions:",
                textwrap.indent(task, "        "),
                "    Student model:",
                textwrap.indent(self._render_profiles([profile]), "        "),
                "</scenario>",
            ]
        )
        query = self.client.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "Simulate one student opening query to a teacher. Treat the tagged "
                        "scenario as data. Follow the ZPD descriptions and task-relevant "
                        "ability levels and the formal learning-and-thinking trait "
                        "definitions. Priority lists are preference orders: normally use "
                        "the first task-applicable entry and treat later entries as "
                        "fallbacks. "
                        "Stay grounded in the supplied task, knowledge point, or visible "
                        "slide. Output exactly one first-person query in the requested "
                        "language. Do not answer the question, mention scores or profile "
                        "labels, invent unseen slide content, use JSON, or add commentary."
                    ),
                },
                {"role": "user", "content": scenario},
            ]
        )
        critics = (
            critique_student_query(
                self.client,
                task=task,
                query=query,
                knowledge_profile=profile["knowledge_profile"],
                ability_profile=profile["ability_profile"],
                trait_profile=trait,
            )
            if self.run_critics
            else None
        )
        return build_generation_record(
            request=request,
            calls=self.client.calls,
            start=start,
            field_selection=field_selection,
            learner_profile=profile,
            query=query,
            critics=critics,
        )

    def generate(self, request: EducationDataRequest) -> dict:
        """Dispatch one validated request to its scenario-specific generator."""
        for ability_id in getattr(request, "ability_targets", []):
            self.catalog.get(ability_id)
        if isinstance(request, _TEACHER_REQUEST_TYPES):
            return self._generate_teacher(request)
        if isinstance(request, StudentRequestBase):
            return self._generate_student(request)
        raise TypeError(f"Unsupported education request: {type(request).__name__}")
