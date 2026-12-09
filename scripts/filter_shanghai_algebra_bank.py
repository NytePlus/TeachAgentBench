#!/usr/bin/env python3
"""Remove unusable questions consistently from the Shanghai algebra bank."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

DEFAULT_ROOT = Path(
    "data/上海高考数学考纲调研与代数题库/02_高考数学代数题库（12898题）"
)
DEFAULT_SEMESTER = "高一上（沪教必修一）"
CHOICE_TYPES = {"single", "multiple", "choice"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSONL file as objects."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def rejection_reasons(question: dict[str, Any], semester: str) -> list[str]:
    """Return requested hard-rejection reasons for one semester question."""
    if question.get("curriculum_semester_shanghai") != semester:
        return []
    reasons = []
    if not str(question.get("answer") or "").strip():
        reasons.append("answer_missing")
    if question.get("has_image"):
        reasons.append("image_asset_missing")
    if question.get("type") in CHOICE_TYPES and not question.get("options"):
        reasons.append("choice_options_missing")
    return reasons


def rejected_questions(
    rows: Iterable[dict[str, Any]], semester: str
) -> tuple[set[str], Counter]:
    """Collect the de-duplicated rejected IDs and per-reason source counts."""
    rejected = set()
    counts = Counter()
    for question in rows:
        reasons = rejection_reasons(question, semester)
        if reasons:
            rejected.add(str(question["id"]))
            counts.update(reasons)
    return rejected, counts


def _atomic_write(path: Path, content: bytes) -> None:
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


def _jsonl_bytes(rows: Iterable[dict[str, Any]]) -> bytes:
    return ("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)).encode(
        "utf-8"
    )


def _ordered_counts(values: Iterable[Any], existing: dict) -> dict[str, int]:
    counts = Counter(str(value) for value in values)
    ordered = {key: counts.pop(key, 0) for key in existing}
    ordered.update(dict(sorted(counts.items())))
    return {key: value for key, value in ordered.items() if value}


def rebuild_stats(rows: list[dict[str, Any]], previous: dict) -> dict[str, Any]:
    """Recompute every aggregate contained in the delivered stats file."""
    result = dict(previous)
    result["filtered_at"] = "2026-12-08T16:00:00+08:00"
    result["filter"] = {
        "semester": DEFAULT_SEMESTER,
        "rules": [
            "answer_missing",
            "image_asset_missing",
            "choice_options_missing",
        ],
    }
    result["total_questions"] = len(rows)
    result["total_documents"] = len({row["document_id"] for row in rows})
    result["pure_text_questions"] = sum(not row.get("has_image") for row in rows)
    result["has_answer_questions"] = sum(
        bool(str(row.get("answer") or "").strip()) for row in rows
    )
    result["has_analysis_questions"] = sum(
        bool(str(row.get("analysis") or "").strip()) for row in rows
    )
    result["pure_text_complete_qa_questions"] = sum(
        not row.get("has_image")
        and bool(str(row.get("answer") or "").strip())
        and bool(str(row.get("analysis") or "").strip())
        for row in rows
    )
    result["pure_algebra_only_questions"] = sum(
        row.get("is_pure_algebra_only") is True for row in rows
    )
    result["with_method_tags"] = sum(bool(row.get("method_tags")) for row in rows)
    result["with_general_strategy_tags"] = sum(
        bool(row.get("general_strategy_tags")) for row in rows
    )
    mappings = {
        "by_grade": (row.get("grade") or "未标注" for row in rows),
        "by_exam_category": (
            row.get("exam_category_zh") or "未分类/其他" for row in rows
        ),
        "by_type": (row.get("type") or "未标注" for row in rows),
        "by_difficulty": (row.get("difficulty_level") for row in rows),
        "by_year": (row.get("source_year") or "未标注" for row in rows),
        "by_pep_semester": (
            row.get("curriculum_semester_pep") or "未标注" for row in rows
        ),
        "by_shanghai_semester": (
            row.get("curriculum_semester_shanghai") or "未标注" for row in rows
        ),
        "by_module_l1": (
            item for row in rows for item in row.get("knowledge_l1") or []
        ),
        "by_general_strategy": (
            item for row in rows for item in row.get("general_strategy_tags") or []
        ),
        "by_mact_hint": (item for row in rows for item in row.get("mact_hints") or []),
    }
    for key, values in mappings.items():
        result[key] = _ordered_counts(values, previous.get(key, {}))
    matrix = {}
    for module in result["by_module_l1"]:
        categories = Counter()
        for row in rows:
            if module in (row.get("knowledge_l1") or []):
                categories[row.get("exam_category_zh") or "未分类/其他"] += 1
        previous_categories = previous.get("module_x_exam_category", {}).get(module, {})
        matrix[module] = _ordered_counts(
            (category for category, count in categories.items() for _ in range(count)),
            previous_categories,
        )
    result["module_x_exam_category"] = matrix
    return result


def filter_bank(root: Path, *, semester: str, backup_dir: Path) -> dict[str, Any]:
    """Delete rejected IDs from every bank representation and update statistics."""
    root = Path(root).resolve()
    main_path = root / "algebra_questions_full.jsonl"
    rows = read_jsonl(main_path)
    rejected, reasons = rejected_questions(rows, semester)
    if not rejected:
        raise ValueError("No matching invalid questions were found")
    files = [
        main_path,
        root / "algebra_pure_text_complete.jsonl",
        *sorted((root / "by_exam_category").glob("*.jsonl")),
        root / "algebra_index.csv",
        root / "stats.json",
    ]
    backup_dir.mkdir(parents=True, exist_ok=False)
    for path in files:
        relative = path.relative_to(root)
        destination = backup_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)

    retained = [row for row in rows if str(row["id"]) not in rejected]
    _atomic_write(main_path, _jsonl_bytes(retained))
    file_counts = {main_path.name: (len(rows), len(retained))}
    for path in [
        root / "algebra_pure_text_complete.jsonl",
        *sorted((root / "by_exam_category").glob("*.jsonl")),
    ]:
        source_rows = read_jsonl(path)
        target_rows = [row for row in source_rows if str(row["id"]) not in rejected]
        _atomic_write(path, _jsonl_bytes(target_rows))
        file_counts[path.relative_to(root).as_posix()] = (
            len(source_rows),
            len(target_rows),
        )

    index_path = root / "algebra_index.csv"
    with index_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        index_rows = list(reader)
    retained_index = [row for row in index_rows if row["id"] not in rejected]
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8-sig",
        newline="",
        dir=index_path.parent,
        prefix=f".{index_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(retained_index)
        temporary_index = Path(handle.name)
    temporary_index.replace(index_path)
    file_counts[index_path.name] = (len(index_rows), len(retained_index))

    stats_path = root / "stats.json"
    previous_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    updated_stats = rebuild_stats(retained, previous_stats)
    _atomic_write(
        stats_path,
        (json.dumps(updated_stats, ensure_ascii=False, indent=2) + "\n").encode(),
    )

    full_ids = {str(row["id"]) for row in retained}
    category_ids = {
        str(row["id"])
        for path in (root / "by_exam_category").glob("*.jsonl")
        for row in read_jsonl(path)
    }
    if category_ids != full_ids:
        raise ValueError("Category JSONL files do not partition the filtered bank")
    if {row["id"] for row in retained_index} != full_ids:
        raise ValueError("CSV index IDs do not match the filtered bank")
    complete_ids = {
        str(row["id"]) for row in read_jsonl(root / "algebra_pure_text_complete.jsonl")
    }
    expected_complete_ids = {
        str(row["id"])
        for row in retained
        if not row.get("has_image")
        and bool(str(row.get("answer") or "").strip())
        and bool(str(row.get("analysis") or "").strip())
    }
    if complete_ids != expected_complete_ids:
        raise ValueError("Complete-QA JSONL no longer matches its documented predicate")
    return {
        "semester": semester,
        "reason_counts": dict(reasons),
        "unique_questions_removed": len(rejected),
        "questions_before": len(rows),
        "questions_after": len(retained),
        "backup_dir": str(backup_dir),
        "files": {
            name: {"before": before, "after": after}
            for name, (before, after) in file_counts.items()
        },
    }


def main() -> None:
    """Filter the bank with an explicit external backup."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--semester", default=DEFAULT_SEMESTER)
    parser.add_argument("--backup-dir", type=Path, required=True)
    args = parser.parse_args()
    report = filter_bank(args.root, semester=args.semester, backup_dir=args.backup_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
