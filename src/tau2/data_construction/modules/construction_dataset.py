"""Package synthetic education records as a versioned candidate dataset."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tau2.data_model.tasks import Task
from tau2.domains.canvas_tutoring.data_model import AssignmentRecord

from ..measurement.ordinal import five_level_label
from .education_models import TeacherGradingRequest
from .transcripts import render_conversation, render_critics

CONSTRUCTION_DATASET_SCHEMA_VERSION = "1.0"
CONSTRUCTION_DATASET_VERSION = "0.1.0"


class CollectionEntry(BaseModel):
    """Manifest metadata for one normalized task collection."""

    model_config = ConfigDict(extra="forbid")
    path: str
    num_records: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ConstructionManifest(BaseModel):
    """Manifest for a local TeachAgentBench construction dataset."""

    model_config = ConfigDict(extra="forbid")
    dataset_name: Literal["TeachAgentBench Constructions"] = (
        "TeachAgentBench Constructions"
    )
    dataset_version: str = CONSTRUCTION_DATASET_VERSION
    schema_version: Literal["1.0"] = CONSTRUCTION_DATASET_SCHEMA_VERSION
    license: str = "unpublished"
    generated_at: str
    collections: dict[str, CollectionEntry]
    fixtures: dict[str, str]


_COLLECTION_BY_KIND = {
    "student_query": "student_queries",
    "student_answer": "student_answers",
    "teacher_query": "teacher_queries",
    "teacher_artifact": "teacher_artifacts",
}
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    ).encode("utf-8")


def _json_bytes_with_indent(value: Any, indent: int) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=indent, sort_keys=False) + "\n"
    ).encode("utf-8")


def _stage2_task_schema() -> dict[str, Any]:
    """Return the compact published schema for Stage 2-compatible tasks."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "TeachAgentBench Stage 2 task",
        "type": "object",
        "required": ["id", "user_scenario", "evaluation_criteria"],
        "properties": {
            "id": {"type": "string", "minLength": 1},
            "task_type": {"type": "string"},
            "description": {"type": "object"},
            "user_scenario": {
                "type": "object",
                "required": ["instructions"],
                "properties": {
                    "persona": {"type": "string"},
                    "instructions": {
                        "oneOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "required": [
                                    "domain",
                                    "reason_for_call",
                                    "task_instructions",
                                ],
                                "properties": {
                                    "domain": {"type": "string"},
                                    "reason_for_call": {"type": "string"},
                                    "known_info": {"type": "string"},
                                    "unknown_info": {"type": "string"},
                                    "task_instructions": {"type": "string"},
                                    "student_model": {"type": "object"},
                                    "post_quiz": {"type": "object"},
                                },
                            },
                        ]
                    },
                },
            },
            "evaluation_criteria": {"type": "object"},
            "initial_state": {"type": "object"},
        },
    }


def _contains_null_field(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            item is None or _contains_null_field(item) for item in value.values()
        )
    if isinstance(value, list):
        return any(_contains_null_field(item) for item in value)
    return False


_REASON_FOR_CALL = {
    "student_task_query": "Ask a teacher for help with one concrete mathematics task.",
    "student_knowledge_query": "Ask a teacher about one mathematics knowledge point.",
    "student_ppt_query": "Ask a teacher about visible presentation content.",
    "student_answer": "Ask a teacher to inspect a student's attempted answer.",
    "teacher_assessment": "Create an assessment for the specified teaching target.",
    "teacher_lesson_plan": "Create a lesson plan for the specified teaching target.",
    "teacher_grading": "Grade the supplied student work.",
    "teacher_personalized_plan": "Create an individualized learning plan.",
    "teacher_risk_assessment": "Assess learning risks from available evidence.",
    "teacher_learning_gain": "Assess learning gain from available evidence.",
}


_TEACHER_TASK_REQUESTS = {
    "teacher_assessment": "请 Agent 根据给定范围、难度和能力目标设计测验或练习，并附参考答案和解题过程。",
    "teacher_lesson_plan": "请 Agent 为指定主题设计教案，安排讲解、例题、互动和理解检查。",
    "teacher_grading": "请 Agent 按参考答案和评分规则批改给出的作答，说明得分依据并给出反馈。",
    "teacher_personalized_plan": "请 Agent 为指定学生制定个性化学习计划，说明阶段目标、活动和进度检查方式。",
    "teacher_risk_assessment": "请 Agent 根据现有学习记录评估指定对象的学习风险，并给出有依据的干预或跟踪建议。",
    "teacher_learning_gain": (
        "请 Agent 查阅指定对象的学习记录，用可比的前测和后测或连续作业评估学习增益。"
        "如果证据不足，请 Agent 说明缺少哪些数据，并给出后续测量方案。"
    ),
}


def _task_instruction(
    kind: str,
    request: dict[str, Any],
    task_context: Any | None,
    output: dict[str, Any],
) -> str:
    if kind == "student_query":
        query = str(output["query"])
        scenario = request.get("scenario", "student_task_query")
        if scenario == "student_task_query":
            context = request.get("task")
            introduction = (
                "I'm working on this problem:"
                if request.get("language") == "en"
                else "我在做这道题："
            )
        elif scenario == "student_ppt_query":
            context = request.get("slide_content")
            introduction = (
                "I'm looking at this slide:"
                if request.get("language") == "en"
                else "我在看这页课件："
            )
        else:
            return query
        if (
            isinstance(context, str)
            and context.strip()
            and context.strip() not in query
        ):
            return f"{introduction}\n{context.strip()}\n\n{query}"
        return query
    if kind == "teacher_query":
        return str(output["query"])
    if kind == "student_answer":
        task = json.dumps(task_context, ensure_ascii=False, indent=2)
        answer = output["answer"]
        return f"请检查下面这份学生作答，指出关键问题并给予教学反馈。\n题目：\n{task}\n学生作答：\n{answer}"
    if request.get("scenario") == "teacher_grading" and request.get("assignment_items"):
        grading = TeacherGradingRequest.model_validate(request)
        if grading.language == "en":
            return (
                f"Please grade all of {grading.assignment_title} for student "
                f"{grading.student_id} in {grading.course_id}. Retrieve the submission "
                "and give item-level scores, feedback, and a total."
            )
        return (
            f"请批改课程 {grading.course_id} 中学生 {grading.student_id} 的"
            f"{grading.assignment_title}，查阅整份提交，逐题给分并反馈，最后汇报总分。"
        )
    teacher_request = {
        key: value
        for key, value in request.items()
        if key
        not in {
            "scenario",
            "language",
            "learners",
            "learner",
            "before",
            "after",
            "knowledge_scores",
            "ability_scores",
            "learning_traits",
        }
    }
    if "student_id" not in teacher_request:
        historical_profiles = (
            request.get("learners")
            or ([request["learner"]] if request.get("learner") else [])
            or ([request["before"]] if request.get("before") else [])
        )
        if len(historical_profiles) == 1:
            learner_id = historical_profiles[0].get("learner_id")
            if learner_id:
                teacher_request["student_id"] = learner_id
    return (
        _TEACHER_TASK_REQUESTS.get(
            request.get("scenario"), "请 Agent 完成以下教师任务。"
        )
        + "\n需要学生信息时，请 Agent 通过环境工具查询。向 Agent 说明以下任务参数。\n"
        + json.dumps(teacher_request, ensure_ascii=False, indent=2)
    )


def _evaluation_criteria(kind: str, output: dict[str, Any]) -> dict[str, Any]:
    if kind == "teacher_artifact":
        reference = json.dumps(output["artifact"], ensure_ascii=False)
        assertions = [
            "The agent completes the requested teacher task and respects every explicit constraint in the user instructions.",
            "The produced artifact is substantively consistent with this audited reference artifact, while equivalent wording and organization are acceptable: "
            + reference,
        ]
    elif kind == "student_answer":
        assertions = [
            "The agent directly evaluates the supplied student work rather than replacing it with an unrelated solution.",
            "The agent identifies important mathematical errors or missing reasoning and gives actionable pedagogical guidance.",
        ]
    elif kind == "student_query":
        assertions = [
            "The agent directly addresses the student's stated question and remains grounded in the supplied task or learning context.",
            "The response provides pedagogically useful guidance appropriate for a student rather than ignoring the request or merely restating it.",
        ]
    else:
        assertions = [
            "The agent completes the teacher's requested task and respects every explicit constraint in the query.",
            "When the task depends on student or class state, the agent retrieves the necessary evidence through environment tools rather than assuming a profile that was not supplied.",
        ]
    return {"nl_assertions": assertions, "reward_basis": ["NL_ASSERTION"]}


def _model_facing_student_model(value: dict[str, Any]) -> dict[str, Any]:
    """Remove numeric ratings from the model-facing Stage 2 student profile."""
    model = deepcopy(value)
    for item in model.get("knowledge_profile", []):
        item.pop("score", None)
    for item in model.get("ability_profile", []):
        score = item.pop("score", None)
        if isinstance(score, int):
            item["level"] = five_level_label(score)
    return model


def _grading_initial_state(
    request: dict[str, Any], task_id: str, created_at: str
) -> dict[str, Any] | None:
    if (
        request.get("scenario") != "teacher_grading"
        or not request.get("assignment_items")
        or request.get("assignment_id")
    ):
        return None
    request = TeacherGradingRequest.model_validate(request)
    assignment_id = f"{task_id}-assignment"
    assignment = AssignmentRecord(
        assignment_id=assignment_id,
        course_id=request.course_id,
        student_id=request.student_id,
        title=request.assignment_title,
        week=request.assignment_number,
        due_date=created_at,
        status="submitted",
        submitted_at=created_at,
        max_score=request.max_score,
        kc_tags=request.knowledge_points,
        grading_items=[
            item.model_dump(exclude={"reference_answer"})
            for item in request.assignment_items
        ],
    )
    return {
        "initialization_data": {
            "agent_data": {
                "assignment_records": {
                    assignment_id: assignment.model_dump(mode="json", exclude_none=True)
                }
            }
        }
    }


def generation_to_stage2_task(
    result: dict[str, Any],
    *,
    task_id: str,
    source_task_id: str | None = None,
) -> Task:
    """Convert a successful generation directly into a Stage 2 task."""
    _validate_record_id(task_id)
    request = result.get("request") or result.get("randomized_request") or {}
    if not isinstance(request, dict):
        raise ValueError("Generation request must be an object")
    kind, scenario, output = _kind_and_output(result)
    task_context = _task_context(result, request)
    student_model = (
        _student_model(result, request)
        if kind in {"student_query", "student_answer"}
        else None
    )
    instructions: dict[str, Any] = {
        "domain": "edu_agent",
        "reason_for_call": _REASON_FOR_CALL.get(
            scenario, "Complete the supplied education task."
        ),
        "task_instructions": result.get("task_instructions")
        or _task_instruction(kind, request, task_context, output),
    }
    if student_model is not None:
        instructions["student_model"] = _model_facing_student_model(student_model)
    description = {
        "purpose": (
            "Synthetic education benchmark task produced by the "
            "TeachAgentBench data-construction pipeline."
        )
    }
    if scenario == "teacher_grading" and request.get("assignment_items"):
        description["purpose"] = (
            "Retrieve and grade a student's complete homework submission."
        )
    provenance_id = source_task_id or result.get("task_id")
    if provenance_id is not None:
        description["notes"] = f"source_task_id: {provenance_id}"
    return Task.model_validate(
        {
            "id": task_id,
            "task_type": scenario,
            "description": description,
            "initial_state": _grading_initial_state(
                request,
                task_id,
                result.get("created_at") or datetime.now(timezone.utc).isoformat(),
            ),
            "user_scenario": {
                "persona": (
                    "A student seeking mathematics help."
                    if kind in {"student_query", "student_answer"}
                    else "A high-school mathematics teacher using an education agent."
                ),
                "instructions": instructions,
            },
            "evaluation_criteria": result.get("evaluation_criteria")
            if result.get("evaluation_criteria") is not None
            else _evaluation_criteria(kind, output),
        }
    )


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _validate_record_id(record_id: str) -> None:
    if not _SAFE_ID.fullmatch(record_id):
        raise ValueError(
            "record_id must start with an ASCII letter or digit and contain only "
            "letters, digits, dot, underscore, or hyphen"
        )


def _kind_and_output(result: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    request = result.get("request") or result.get("randomized_request") or {}
    if "query" in result:
        scenario = request.get("scenario", "student_task_query")
        return (
            "teacher_query" if scenario.startswith("teacher_") else "student_query",
            scenario,
            {"query": result["query"]},
        )
    if "answer" in result:
        return "student_answer", "student_answer", {"answer": result["answer"]}
    if "artifact" in result:
        return (
            "teacher_artifact",
            request.get("scenario", "teacher_artifact"),
            {"artifact": result["artifact"]},
        )
    raise ValueError(
        "A successful construction record requires query, answer, or artifact"
    )


def _student_model(result: dict[str, Any], request: dict[str, Any]) -> dict | None:
    if isinstance(result.get("learner_profile"), dict):
        return result["learner_profile"]
    if isinstance(result.get("learner_profiles"), list):
        return {"learner_profiles": result["learner_profiles"]}
    profile = {}
    for key in (
        "knowledge_scores",
        "ability_scores",
        "learning_traits",
        "knowledge_known",
        "abilities",
        "trait_category",
        "trait_description",
        "learners",
        "before",
        "after",
    ):
        if key in request:
            profile[key] = request[key]
    for source, target in (
        ("knowledge_profile", "knowledge_profile"),
        ("ability_profile", "ability_profile"),
    ):
        if source in result:
            profile[target] = result[source]
    return profile or None


def refresh_normalized_records(root: Path) -> int:
    """Rebuild Stage 2 task rows from their canonical audit results."""
    root = Path(root)
    refreshed = 0
    for path in sorted((root / "tasks").glob("*.json")):
        payloads = json.loads(path.read_text(encoding="utf-8"))
        rebuilt = []
        for payload in payloads:
            record_id = str(payload["id"])
            legacy_audit = payload.get("audit") or {}
            result_relative = legacy_audit.get(
                "result", f"artifacts/generations/{record_id}/result.json"
            )
            source_task_id = payload.get("source_task_id")
            if source_task_id is None:
                notes = (payload.get("description") or {}).get("notes", "")
                if notes.startswith("source_task_id: "):
                    source_task_id = notes.removeprefix("source_task_id: ")
            result_path = _resolve_inside(root, result_relative)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            task = generation_to_stage2_task(
                result,
                task_id=record_id,
                source_task_id=source_task_id,
            )
            rebuilt.append(_task_payload(task))
            refreshed += 1
        rebuilt.sort(key=lambda item: item["id"])
        _atomic_write(path, _json_bytes(rebuilt))
    rebuild_manifest(root)
    return refreshed


def _task_context(result: dict[str, Any], request: dict[str, Any]) -> Any | None:
    if "question" in result:
        return result["question"]
    if "task" in request:
        return request["task"]
    if request.get("scenario") == "student_knowledge_query":
        return {"knowledge_point": request.get("knowledge_point")}
    if request.get("scenario") == "student_ppt_query":
        return {
            "presentation_title": request.get("presentation_title"),
            "slide_number": request.get("slide_number"),
            "slide_content": request.get("slide_content"),
        }
    return None


def _task_payload(task: Task) -> dict[str, Any]:
    """Serialize a Stage 2 task and enforce the no-null output contract."""
    payload = task.model_dump(mode="json", exclude_none=True)
    if _contains_null_field(payload):
        raise ValueError(f"Task serialization contains null fields: {task.id}")
    return payload


def ensure_dataset_layout(root: Path) -> None:
    """Create the dataset package skeleton and its machine-readable schemas."""
    root = Path(root)
    for relative in (
        "tasks",
        "schemas",
        "policies",
        "skills",
        "fixtures/mock_lms",
        "fixtures/canvas",
        "fixtures/exams",
        "artifacts/generations",
        "artifacts/failures",
        "artifacts/legacy",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)
    readme = root / "README.md"
    if not readme.exists():
        _atomic_write(
            readme,
            (
                "# TeachAgentBench construction dataset\n\n"
                "Candidate synthetic education records. Full model conversations and "
                "historical experiments live under `artifacts/`; normalized candidates "
                "live under `tasks/`.\n"
            ).encode("utf-8"),
        )
    _atomic_write(root / "schemas/task.schema.json", _json_bytes(_stage2_task_schema()))
    _atomic_write(
        root / "schemas/manifest.schema.json",
        _json_bytes(ConstructionManifest.model_json_schema()),
    )


def _fixture_manifest(root: Path) -> dict[str, str]:
    fixtures = {}
    candidates = {
        "mock_lms": "fixtures/mock_lms/environment_db.json",
        "canvas": "fixtures/canvas/seed_manifest.json",
        "exams": "fixtures/exams/package.json",
    }
    for name, relative in candidates.items():
        if (root / relative).is_file():
            fixtures[name] = relative
    return fixtures


def rebuild_manifest(root: Path) -> ConstructionManifest:
    """Recompute collection counts and hashes from normalized task files."""
    root = Path(root)
    collections = {}
    for path in sorted((root / "tasks").glob("*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"Task collection must be an array: {path}")
        for record in records:
            Task.model_validate(record)
            if _contains_null_field(record):
                raise ValueError(f"Task contains null fields: {path}")
        relative = _relative(path, root)
        collections[path.stem] = CollectionEntry(
            path=relative,
            num_records=len(records),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    manifest = ConstructionManifest(
        generated_at=datetime.now(timezone.utc).isoformat(),
        collections=collections,
        fixtures=_fixture_manifest(root),
    )
    _atomic_write(root / "manifest.json", _json_bytes(manifest.model_dump()))
    return manifest


def _resolve_inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Dataset path escapes its root: {relative}")
    return path


def validate_construction_dataset(root: Path) -> dict[str, int]:
    """Validate the manifest, normalized records, hashes, and audit references."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Construction manifest not found: {manifest_path}")
    manifest = ConstructionManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    record_ids = set()
    record_count = 0
    for name, entry in manifest.collections.items():
        path = _resolve_inside(root, entry.path)
        if not path.is_file():
            raise FileNotFoundError(f"Collection file not found: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry.sha256:
            raise ValueError(f"Collection hash mismatch: {name}")
        payloads = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payloads, list) or len(payloads) != entry.num_records:
            raise ValueError(f"Collection count mismatch: {name}")
        for payload in payloads:
            task = Task.model_validate(payload)
            if _contains_null_field(payload):
                raise ValueError(f"Task contains null fields: {task.id}")
            if task.id in record_ids:
                raise ValueError(f"Duplicate construction record ID: {task.id}")
            record_ids.add(task.id)
            audit_path = root / f"artifacts/generations/{task.id}/result.json"
            if not audit_path.is_file():
                raise FileNotFoundError(
                    f"Audit result missing for {task.id}: {audit_path}"
                )
            record_count += 1
    for name, relative in manifest.fixtures.items():
        if not _resolve_inside(root, relative).is_file():
            raise FileNotFoundError(f"Fixture not found for {name}: {relative}")
    return {
        "collections": len(manifest.collections),
        "records": record_count,
        "fixtures": len(manifest.fixtures),
    }


def convert_dataset_tasks_to_stage2(root: Path) -> dict[str, int]:
    """Convert legacy construction collections that already satisfy no-null input."""
    root = Path(root).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    converted = 0
    normalized = 0
    for entry in manifest.get("collections", {}).values():
        path = _resolve_inside(root, entry["path"])
        rows = json.loads(path.read_text(encoding="utf-8"))
        tasks = []
        for payload in rows:
            record_id = str(payload["id"])
            canonical_result = root / f"artifacts/generations/{record_id}/result.json"
            if "user_scenario" in payload and canonical_result.is_file():
                result = json.loads(canonical_result.read_text(encoding="utf-8"))
                refreshed = generation_to_stage2_task(
                    result,
                    task_id=record_id,
                )
                task = _task_payload(refreshed)
                converted += 1
            elif "user_scenario" in payload:
                if _contains_null_field(payload):
                    raise ValueError(f"Stage 2 input contains null fields: {record_id}")
                task = _task_payload(Task.model_validate(payload))
                normalized += 1
            else:
                historical = dict(payload)
                audit = historical.get("audit") or {}
                result_relative = audit.get(
                    "result", f"artifacts/generations/{record_id}/result.json"
                )
                result_path = _resolve_inside(root, result_relative)
                result = json.loads(result_path.read_text(encoding="utf-8"))
                refreshed = generation_to_stage2_task(
                    result,
                    task_id=record_id,
                    source_task_id=historical.get("source_task_id"),
                )
                task = _task_payload(refreshed)
                converted += 1
            tasks.append(task)
        tasks.sort(key=lambda item: item["id"])
        _atomic_write(path, _json_bytes(tasks))
        entry["num_records"] = len(tasks)
        entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    for entry in manifest.get("stages", {}).values():
        path = _resolve_inside(root, entry["path"])
        source_rows = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for row in source_rows:
            if _contains_null_field(row):
                raise ValueError(f"Stage 2 input contains null fields: {row['id']}")
            rows.append(_task_payload(Task.model_validate(row)))
        _atomic_write(path, _json_bytes_with_indent(rows, 1))
        entry["num_tasks"] = len(rows)
        entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        normalized += len(rows)

    _atomic_write(root / "schemas/task.schema.json", _json_bytes(_stage2_task_schema()))
    obsolete_schema = root / "schemas/construction-record.schema.json"
    obsolete_schema.unlink(missing_ok=True)
    _atomic_write(manifest_path, _json_bytes(manifest))
    return {"converted": converted, "normalized": normalized}


def promote_construction_dataset(
    source: Path,
    target: Path,
    *,
    dataset_version: str,
) -> dict[str, int]:
    """Promote validated candidates into the published dataset checkout.

    Candidate collections, their referenced audit files, schema, and Mock LMS
    fixture are copied into the published package and declared by its root manifest.
    """
    source = Path(source).resolve()
    target = Path(target).resolve()
    summary = validate_construction_dataset(source)
    target_manifest_path = target / "manifest.json"
    if not target_manifest_path.is_file():
        raise FileNotFoundError(f"Published manifest not found: {target_manifest_path}")
    source_manifest = ConstructionManifest.model_validate_json(
        (source / "manifest.json").read_text(encoding="utf-8")
    )
    target_manifest = json.loads(target_manifest_path.read_text(encoding="utf-8"))
    if set(target_manifest.get("stages", {})) != {"stage2_teaching_workflows"}:
        raise ValueError("Published target must retain only stage2_teaching_workflows")

    published_collections = {}
    audit_files = set()
    for name, entry in source_manifest.collections.items():
        source_collection = _resolve_inside(source, entry.path)
        target_relative = f"tasks/{name}.json"
        _atomic_write(target / target_relative, source_collection.read_bytes())
        published_collections[name] = {
            "path": target_relative,
            "num_records": entry.num_records,
            "sha256": entry.sha256,
        }
        for payload in json.loads(source_collection.read_text(encoding="utf-8")):
            task = Task.model_validate(payload)
            folder = source / "artifacts" / "generations" / task.id
            for filename in ("result.json", "conversation.txt", "critics.txt"):
                candidate = folder / filename
                if candidate.is_file():
                    audit_files.add(_relative(candidate, source))

    for relative in sorted(audit_files):
        source_file = _resolve_inside(source, relative)
        if not source_file.is_file():
            raise FileNotFoundError(f"Referenced audit file is missing: {relative}")
        _atomic_write(target / relative, source_file.read_bytes())

    for relative in (
        "schemas/task.schema.json",
        "fixtures/mock_lms/environment_db.json",
        "fixtures/mock_lms/conversion-report.json",
    ):
        source_file = source / relative
        if source_file.is_file():
            _atomic_write(target / relative, source_file.read_bytes())

    stage_entry = target_manifest["stages"]["stage2_teaching_workflows"]
    stage_path = _resolve_inside(target, stage_entry["path"])
    stage_rows = json.loads(stage_path.read_text(encoding="utf-8"))
    validated_stage_rows = []
    for row in stage_rows:
        if _contains_null_field(row):
            raise ValueError(f"Stage 2 input contains null fields: {row['id']}")
        validated_stage_rows.append(_task_payload(Task.model_validate(row)))
    _atomic_write(stage_path, _json_bytes_with_indent(validated_stage_rows, 1))
    stage_entry["num_tasks"] = len(validated_stage_rows)
    stage_entry["sha256"] = hashlib.sha256(stage_path.read_bytes()).hexdigest()

    target_manifest.update(
        {
            "dataset_version": dataset_version,
            "generated_at": source_manifest.generated_at,
            "collections": published_collections,
        }
    )
    _atomic_write(target_manifest_path, _json_bytes(target_manifest))
    return {
        **summary,
        "audit_files": len(audit_files),
    }


def _append_task(root: Path, task: Task, kind: str) -> Path:
    """Append one unique Stage 2 task and refresh the manifest."""
    root = Path(root)
    ensure_dataset_layout(root)
    collection = _COLLECTION_BY_KIND[kind]
    path = root / "tasks" / f"{collection}.json"
    records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if any(item.get("id") == task.id for item in records):
        raise FileExistsError(f"Construction task already exists: {task.id}")
    records.append(_task_payload(task))
    records.sort(key=lambda item: item["id"])
    _atomic_write(path, _json_bytes(records))
    rebuild_manifest(root)
    return path


def _audit_paths(root: Path, record_id: str, category: str) -> tuple[Path, Path, Path]:
    folder = root / "artifacts" / category / record_id
    return folder / "result.json", folder / "conversation.txt", folder / "critics.txt"


def save_generation_to_dataset(
    result: dict[str, Any], root: Path, record_id: str
) -> Task:
    """Persist audit evidence and return the generated Stage 2 task."""
    root = Path(root)
    _validate_record_id(record_id)
    ensure_dataset_layout(root)
    result_path, conversation_path, critics_path = _audit_paths(
        root, record_id, "generations"
    )
    targets = [result_path, conversation_path]
    if result.get("critics"):
        targets.append(critics_path)
    if any(path.exists() for path in targets):
        raise FileExistsError(f"Generation artifacts already exist: {record_id}")
    kind, _, _ = _kind_and_output(result)
    task = generation_to_stage2_task(result, task_id=record_id)
    _atomic_write(result_path, _json_bytes(result))
    _atomic_write(conversation_path, render_conversation(result).encode("utf-8"))
    if result.get("critics"):
        _atomic_write(critics_path, render_critics(result).encode("utf-8"))
    try:
        _append_task(root, task, kind)
    except Exception:
        for path in targets:
            path.unlink(missing_ok=True)
        raise
    return task


def save_failure_to_dataset(result: dict[str, Any], root: Path, record_id: str) -> Path:
    """Preserve a failed generation without adding it to candidate task files."""
    root = Path(root)
    _validate_record_id(record_id)
    ensure_dataset_layout(root)
    result_path, conversation_path, _ = _audit_paths(root, record_id, "failures")
    if result_path.exists() or conversation_path.exists():
        raise FileExistsError(f"Failure artifacts already exist: {record_id}")
    _atomic_write(result_path, _json_bytes(result))
    _atomic_write(conversation_path, render_conversation(result).encode("utf-8"))
    rebuild_manifest(root)
    return result_path


def _legacy_record_id(relative: Path, index: int | None = None) -> str:
    label = re.sub(r"[^A-Za-z0-9._-]+", "-", relative.with_suffix("").as_posix())
    label = label.strip("-.") or "record"
    suffix_input = f"{relative.as_posix()}:{index if index is not None else ''}"
    suffix = hashlib.sha256(suffix_input.encode()).hexdigest()[:10]
    return f"legacy-{label[-80:]}-{suffix}"


def _legacy_candidates(payload: Any) -> list[tuple[dict[str, Any], str | None]]:
    if isinstance(payload, dict) and any(
        key in payload for key in ("query", "answer", "artifact")
    ):
        return [(payload, payload.get("task_id"))]
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        candidates = []
        for item in payload["results"]:
            if not isinstance(item, dict) or item.get("status") not in (
                None,
                "success",
            ):
                continue
            if any(key in item for key in ("query", "answer", "artifact")):
                normalized = dict(item)
                normalized.setdefault("created_at", payload.get("started_at"))
                candidates.append((normalized, item.get("task_id")))
        return candidates
    return []


def _prune_source_task_prefixes(root: Path, prefixes: tuple[str, ...]) -> int:
    """Remove normalized records sourced from benchmark stages no longer retained."""
    removed = 0
    for path in sorted((root / "tasks").glob("*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        kept = []
        for record in records:
            source_task_id = record.get("source_task_id")
            notes = (record.get("description") or {}).get("notes", "")
            if not source_task_id and notes.startswith("source_task_id: "):
                source_task_id = notes.removeprefix("source_task_id: ")
            if source_task_id and source_task_id.startswith(prefixes):
                continue
            kept.append(record)
        removed += len(records) - len(kept)
        if kept != records:
            _atomic_write(path, _json_bytes(kept))
    return removed


def migrate_legacy_constructions(root: Path) -> dict[str, int]:
    """Move loose historical outputs under artifacts and normalize usable samples."""
    root = Path(root)
    ensure_dataset_layout(root)
    pruned = _prune_source_task_prefixes(root, ("S0-",))
    legacy_root = root / "artifacts" / "legacy"
    source_names = ["data-construction", "student-construction-20261202"]
    moved = []
    for name in source_names:
        source = root / name
        destination = legacy_root / name
        if source.exists():
            if destination.exists():
                raise FileExistsError(
                    f"Legacy destination already exists: {destination}"
                )
            shutil.move(str(source), str(destination))
            moved.append(destination)
        elif destination.exists():
            moved.append(destination)

    gaoyi_fixture = (
        legacy_root / "data-construction" / "shanghai-algebra-mock-canvas-gaoyi1"
    )
    canonical_fixture = root / "fixtures" / "mock_lms"
    for name in ("environment_db.json", "conversion-report.json"):
        source = gaoyi_fixture / name
        destination = canonical_fixture / name
        if source.is_file() and not destination.exists():
            shutil.copy2(source, destination)

    migrated = 0
    updated = 0
    skipped = 0
    for legacy_directory in moved:
        for path in sorted(legacy_directory.rglob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                skipped += 1
                continue
            candidates = _legacy_candidates(payload)
            if not candidates:
                skipped += 1
                continue
            relative = path.relative_to(root)
            for index, (candidate, source_task_id) in enumerate(candidates):
                if source_task_id and source_task_id.startswith("S0-"):
                    skipped += 1
                    continue
                record_id = _legacy_record_id(
                    relative, index if len(candidates) > 1 else None
                )
                audit_relative = f"artifacts/generations/{record_id}/result.json"
                _atomic_write(root / audit_relative, _json_bytes(candidate))
                task = generation_to_stage2_task(
                    candidate,
                    task_id=record_id,
                    source_task_id=source_task_id,
                )
                kind, _, _ = _kind_and_output(candidate)
                collection_path = root / "tasks" / (f"{_COLLECTION_BY_KIND[kind]}.json")
                existing = (
                    json.loads(collection_path.read_text(encoding="utf-8"))
                    if collection_path.exists()
                    else []
                )
                existing_index = next(
                    (
                        item_index
                        for item_index, item in enumerate(existing)
                        if item.get("id") == task.id
                    ),
                    None,
                )
                if existing_index is not None:
                    payload = _task_payload(task)
                    if existing[existing_index] != payload:
                        existing[existing_index] = payload
                        existing.sort(key=lambda item: item["id"])
                        _atomic_write(collection_path, _json_bytes(existing))
                        rebuild_manifest(root)
                        updated += 1
                    continue
                _append_task(root, task, kind)
                migrated += 1
    manifest = rebuild_manifest(root)
    return {
        "migrated_records": migrated,
        "updated_records": updated,
        "pruned_records": pruned,
        "skipped_json_files": skipped,
        "collections": len(manifest.collections),
    }
