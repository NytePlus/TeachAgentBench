# Adapted from CinderD/TeachArena d9a673dc (CC BY 4.0); see NOTICE.md.
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolMessage,
)

QUIZ_TOOLS = {"create_quiz", "create_quiz_with_questions", "add_quiz_question"}
SLIDES_TOOLS = {
    "gs_update_slide_content",
    "gs_add_slide",
    "add_slide_to_presentation",
    "gs_replace_text_in_presentation",
    "update_slide_content",
    "create_slides",
    "update_slide",
}
DOCUMENT_TOOLS = {
    "create_page",
    "update_page",
    "create_canvas_page",
    "update_canvas_page",
    "create_document",
    "update_document",
    "gs_create_document",
    "create_spreadsheet",
    "update_spreadsheet",
    "gs_update_spreadsheet",
}
ARTIFACT_TOOLS = QUIZ_TOOLS | SLIDES_TOOLS | DOCUMENT_TOOLS


def compact_json(value: Any, max_chars: int = 4000) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    except Exception:
        text = str(value)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def parse_tool_result(content: Any) -> Any:
    if content is None:
        return None
    if not isinstance(content, str):
        return content
    stripped = content.strip()
    if not stripped:
        return stripped
    try:
        return json.loads(stripped)
    except Exception:
        return stripped


def flatten_messages(trajectory: list[Message]) -> list[Message]:
    flattened: list[Message] = []
    for message in trajectory:
        if isinstance(message, MultiToolMessage):
            flattened.extend(message.tool_messages)
        else:
            flattened.append(message)
    return flattened


def successful_artifact_tool_calls(trajectory: list[Message]) -> list[dict[str, Any]]:
    messages = flatten_messages(trajectory)
    tool_results: dict[str, ToolMessage] = {
        message.id: message
        for message in messages
        if isinstance(message, ToolMessage)
        and message.requestor == "assistant"
        and not message.error
    }
    any_tool_results = any(
        isinstance(message, ToolMessage) and message.requestor == "assistant"
        for message in messages
    )

    calls: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, AssistantMessage) or not message.tool_calls:
            continue
        for tool_call in message.tool_calls:
            tool_name = (tool_call.name or "").lower()
            if tool_name not in ARTIFACT_TOOLS:
                continue
            if tool_call.id and any_tool_results and tool_call.id not in tool_results:
                continue
            result_message = tool_results.get(tool_call.id)
            calls.append(
                {
                    "id": tool_call.id,
                    "tool": tool_call.name,
                    "arguments": tool_call.arguments or {},
                    "result": parse_tool_result(result_message.content)
                    if result_message is not None
                    else None,
                }
            )
    return calls


def _model_dump(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    return getattr(value, "__dict__", {})


def _value_ids(value: Any, keys: set[str]) -> set[str]:
    ids: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in keys and item:
                ids.add(str(item))
            else:
                ids.update(_value_ids(item, keys))
    elif isinstance(value, list):
        for item in value:
            ids.update(_value_ids(item, keys))
    elif isinstance(value, str) and keys == {"path"}:
        if "/" in value or "\\" in value or value.endswith((".docx", ".pptx", ".xlsx")):
            ids.add(value)
    return ids


def _format_quiz(quiz_id: str, quiz: Any) -> str:
    data = _model_dump(quiz)
    lines = [
        f"Quiz {quiz_id}: {data.get('title', '')}",
        f"description: {data.get('description', '')}",
    ]
    for index, question in enumerate(data.get("questions") or [], 1):
        q = _model_dump(question)
        lines.append(
            f"Q{index} [{q.get('kc', '')}] {q.get('text', q.get('question_text', ''))}"
        )
        choices = q.get("choices") or {}
        if choices:
            lines.append(f"choices: {compact_json(choices, 1000)}")
        if q.get("correct_choice"):
            lines.append(f"correct_choice: {q.get('correct_choice')}")
    return "\n".join(line for line in lines if line.strip())


def _format_page(page_id: str, page: Any) -> str:
    data = _model_dump(page)
    return "\n".join(
        [
            f"Page {page_id}: {data.get('title', '')}",
            f"published: {data.get('published')}",
            f"body: {data.get('body', '')}",
        ]
    )


def _format_presentation(
    presentation_id: str, presentation: Any, slide_ids: set[str]
) -> str:
    data = _model_dump(presentation)
    slides = data.get("slides") or []
    if not slide_ids:
        slide_ids = set(data.get("updated_slide_ids") or []) | set(
            data.get("added_slide_ids") or []
        )
    if slide_ids:
        slides = [
            slide
            for slide in slides
            if str(_model_dump(slide).get("slide_id")) in slide_ids
        ]
    lines = [f"Presentation {presentation_id}: {data.get('title', '')}"]
    for slide in slides:
        s = _model_dump(slide)
        lines.append(
            "\n".join(
                [
                    f"Slide {s.get('slide_id')} index={s.get('slide_index')}",
                    f"title: {s.get('title', '')}",
                    f"body: {s.get('body', '')}",
                    f"speaker_notes: {s.get('speaker_notes', '')}",
                    f"image_url: {s.get('image_url', '')}",
                ]
            )
        )
    return "\n".join(line for line in lines if line.strip())


def _workspace_paths(filename: str, artifact_type: str) -> list[Path]:
    path = Path(filename)
    if path.is_absolute():
        return [path]
    candidates = [path]
    try:
        from tau2.domains.edu_agent import utils as edu_utils

        if artifact_type == "document":
            candidates.append(Path(edu_utils.DOCS_WORKSPACE) / filename)
        elif artifact_type == "slides":
            candidates.append(Path(edu_utils.SLIDES_WORKSPACE) / filename)
        elif artifact_type == "spreadsheet":
            candidates.append(Path(edu_utils.EXCEL_WORKSPACE) / filename)
    except Exception:
        pass
    return candidates


def _read_docx(path: Path) -> str | None:
    try:
        from docx import Document

        document = Document(str(path))
        lines: list[str] = []
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if text:
                lines.append(text)
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    lines.append(" | ".join(cells))
        return "\n".join(lines)
    except Exception:
        return None


def _read_pptx(path: Path) -> str | None:
    try:
        from pptx import Presentation

        presentation = Presentation(str(path))
        lines: list[str] = []
        for index, slide in enumerate(presentation.slides, 1):
            slide_lines = [f"Slide {index}"]
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text and shape.text.strip():
                    slide_lines.append(shape.text.strip())
            try:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    slide_lines.append(f"notes: {notes}")
            except Exception:
                pass
            if len(slide_lines) > 1:
                lines.append("\n".join(slide_lines))
        return "\n\n".join(lines)
    except Exception:
        return None


def _read_xlsx(path: Path) -> str | None:
    try:
        from openpyxl import load_workbook

        workbook = load_workbook(str(path), data_only=False, read_only=True)
        lines: list[str] = []
        for sheet in workbook.worksheets:
            lines.append(f"Sheet {sheet.title}")
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                if any(value.strip() for value in values):
                    lines.append(" | ".join(values))
        return "\n".join(lines)
    except Exception:
        return None


def _read_file_artifact(path_text: str, artifact_type: str) -> str | None:
    for path in _workspace_paths(path_text, artifact_type):
        if not path.exists():
            continue
        if path.suffix.lower() == ".docx":
            content = _read_docx(path)
        elif path.suffix.lower() == ".pptx":
            content = _read_pptx(path)
        elif path.suffix.lower() == ".xlsx":
            content = _read_xlsx(path)
        else:
            try:
                content = path.read_text(encoding="utf-8")
            except Exception:
                content = None
        if content:
            return f"File {path}:\n{content}"
    return None


def _collect_db_artifacts(
    calls: list[dict[str, Any]], environment_db: Any
) -> list[str]:
    if environment_db is None:
        return []

    quiz_ids: set[str] = set()
    page_ids: set[str] = set()
    presentation_ids: set[str] = set()
    slide_ids_by_presentation: dict[str, set[str]] = {}

    for call in calls:
        values = [call.get("arguments") or {}, call.get("result")]
        tool = str(call.get("tool") or "").lower()
        for value in values:
            quiz_ids.update(_value_ids(value, {"id", "quiz_id"}))
            page_ids.update(_value_ids(value, {"page_id"}))
            presentation_ids.update(_value_ids(value, {"presentation_id"}))
        if tool in SLIDES_TOOLS:
            args = call.get("arguments") or {}
            result = call.get("result") if isinstance(call.get("result"), dict) else {}
            presentation_id = str(
                args.get("presentation_id") or result.get("presentation_id") or ""
            )
            if presentation_id:
                slide_ids = slide_ids_by_presentation.setdefault(presentation_id, set())
                for key in ("slide_id", "new_slide_id"):
                    if args.get(key):
                        slide_ids.add(str(args[key]))
                    if result.get(key):
                        slide_ids.add(str(result[key]))

    sections: list[str] = []
    for attr in ("course_quizzes", "created_quizzes"):
        quizzes = getattr(environment_db, attr, {}) or {}
        for quiz_id in quiz_ids:
            if quiz_id in quizzes:
                sections.append(_format_quiz(quiz_id, quizzes[quiz_id]))

    pages = getattr(environment_db, "pages", {}) or {}
    for page_id in page_ids:
        if page_id in pages:
            sections.append(_format_page(page_id, pages[page_id]))

    presentations = getattr(environment_db, "presentations", {}) or {}
    for presentation_id in presentation_ids | set(slide_ids_by_presentation):
        if presentation_id in presentations:
            sections.append(
                _format_presentation(
                    presentation_id,
                    presentations[presentation_id],
                    slide_ids_by_presentation.get(presentation_id, set()),
                )
            )
    return sections


def _collect_file_artifacts(calls: list[dict[str, Any]]) -> list[str]:
    sections: list[str] = []
    for call in calls:
        tool = str(call.get("tool") or "").lower()
        args = call.get("arguments") or {}
        result = call.get("result")
        paths: set[str] = set()
        if tool in {"create_document", "update_document", "gs_create_document"}:
            artifact_type = "document"
            for key in ("output_filename", "file_path", "path"):
                if args.get(key):
                    paths.add(str(args[key]))
            paths.update(_value_ids(result, {"path"}))
        elif tool in {"create_slides", "update_slide", "update_slide_content"}:
            artifact_type = "slides"
            for key in ("output_filename", "output_path", "file_path", "path"):
                if args.get(key):
                    paths.add(str(args[key]))
            paths.update(_value_ids(result, {"path"}))
        elif tool in {
            "create_spreadsheet",
            "update_spreadsheet",
            "gs_update_spreadsheet",
        }:
            artifact_type = "spreadsheet"
            for key in ("output_filename", "output_path", "file_path", "path"):
                if args.get(key):
                    paths.add(str(args[key]))
            paths.update(_value_ids(result, {"path"}))
        else:
            continue
        for path in paths:
            content = _read_file_artifact(path, artifact_type)
            if content:
                sections.append(content)
    return sections


def _collect_tool_argument_artifacts(calls: list[dict[str, Any]]) -> list[str]:
    sections: list[str] = []
    for index, call in enumerate(calls, 1):
        tool = call.get("tool")
        sections.append(
            "\n".join(
                [
                    f"Successful artifact tool call {index}: {tool}",
                    f"arguments: {compact_json(call.get('arguments') or {}, 12000)}",
                    f"tool_result_metadata: {compact_json(call.get('result'), 3000)}",
                ]
            )
        )
    return sections


def build_artifact_context(
    trajectory: list[Message],
    environment_db: Any = None,
    max_chars: int = 24000,
) -> str:
    calls = successful_artifact_tool_calls(trajectory)
    if not calls:
        return ""

    sections = _collect_db_artifacts(calls, environment_db)
    sections.extend(_collect_file_artifacts(calls))
    sections.extend(_collect_tool_argument_artifacts(calls))

    if not sections:
        return ""

    header = (
        "ARTIFACT_EVIDENCE_FROM_SUCCESSFUL_TOOL_CALLS_AND_PERSISTED_STATE\n"
        "Artifact-creating tool results often return only metadata such as an id, "
        "path, or question_count. The artifact body may not appear in ordinary "
        "assistant text. Treat the persisted content below, and the successful "
        "artifact tool-call arguments below when persisted content is unavailable, "
        "as agent-produced evidence. Do not fail an assertion merely because the "
        "tool result itself was metadata-only; fail 'no artifact' only when no "
        "successful artifact-creating tool call exists.\n"
    )
    text = header + "\n\n".join(sections)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"
