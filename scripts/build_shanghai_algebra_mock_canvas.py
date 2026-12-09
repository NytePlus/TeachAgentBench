#!/usr/bin/env python3
"""Convert the Shanghai algebra JSONL bank into a Mock Canvas database.

The source files are never modified. Knowledge labels are normalized to the
course-standard names declared in ``SYLLABUS_KNOWLEDGE_MAP``. The converter is
strict: a source label without an explicit mapping aborts the build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from tau2.data_construction.modules.choice_answers import single_correct_choice

DEFAULT_SOURCE = Path(
    "data/上海高考数学考纲调研与代数题库/"
    "02_高考数学代数题库（12898题）/algebra_questions_full.jsonl"
)
DEFAULT_OUTPUT = Path("data/constructions/fixtures/mock_lms/environment_db.json")
DEFAULT_REPORT = Path("data/constructions/fixtures/mock_lms/conversion-report.json")

# Values are course-standard/report names, not Canvas identifiers. Several
# finer-grained bank labels intentionally map to one syllabus knowledge point.
SYLLABUS_KNOWLEDGE_MAP: dict[tuple[str, str], str] = {
    ("集合与逻辑", "集合的概念与表示"): "集合的概念与表示",
    ("集合与逻辑", "集合之间的关系"): "集合之间的关系",
    ("集合与逻辑", "集合的运算"): "集合的运算",
    ("集合与逻辑", "命题与量词"): "命题与量词",
    ("集合与逻辑", "充分条件与必要条件"): "充分条件与必要条件",
    ("方程与不等式", "等式与不等式的性质"): "等式与不等式的性质",
    ("方程与不等式", "一元二次不等式与方程"): "一元二次不等式与方程",
    ("方程与不等式", "分式与绝对值不等式"): "分式、高次与绝对值不等式",
    ("方程与不等式", "基本不等式及其应用"): "基本不等式及其应用",
    ("方程与不等式", "线性规划"): "二元一次不等式（组）与简单线性规划问题",
    ("函数", "函数的概念与表示"): "函数的概念与表示",
    ("函数", "函数的值域与最值"): "函数的值域与最值",
    ("函数", "函数的单调性"): "函数的单调性",
    ("函数", "函数的奇偶性"): "函数的奇偶性",
    ("函数", "函数的周期性与对称性"): "函数的周期性与对称性",
    ("函数", "幂与指数运算"): "幂、指数、对数运算与函数",
    ("函数", "幂函数"): "幂、指数、对数运算与函数",
    ("函数", "指数函数"): "幂、指数、对数运算与函数",
    ("函数", "对数运算"): "幂、指数、对数运算与函数",
    ("函数", "对数函数"): "幂、指数、对数运算与函数",
    ("函数", "函数的图像与变换"): "函数的图像与变换",
    ("函数", "函数的零点与方程的解"): "函数的零点与方程的解",
    ("函数", "反函数"): "反函数",
    ("三角函数", "任意角与弧度制"): "任意角、弧度制与三角函数定义",
    ("三角函数", "三角比的定义"): "任意角、弧度制与三角函数定义",
    ("三角函数", "同角关系与诱导公式"): "同角关系与诱导公式",
    ("三角函数", "和差角与倍角公式"): "和差角、倍角与辅助角公式",
    (
        "三角函数",
        "正弦、余弦函数的图像与性质",
    ): "正弦、余弦、正切图像与性质",
    ("三角函数", "正切函数的图像与性质"): "正弦、余弦、正切图像与性质",
    (
        "三角函数",
        "函数 y=Asin(ωx+φ) 的图像",
    ): "y=A sin(ωx+φ) 的图像与参数范围",
    ("三角函数", "正弦定理与余弦定理"): "解三角形（正余弦定理与最值）",
    ("三角函数", "三角形中的范围与最值"): "解三角形（正余弦定理与最值）",
    ("三角函数", "三角形的面积"): "解三角形（正余弦定理与最值）",
    ("三角函数", "反三角函数"): "反三角函数",
    ("复数", "复数及其四则运算"): "复数概念与四则运算",
    ("复数", "复数的几何意义"): "复数的几何意义",
    ("复数", "实系数一元二次方程"): "实系数一元二次方程",
    ("复数", "复数的三角形式"): "复数的三角形式",
    ("数列", "数列的概念与递推"): "数列的概念、单调性与递推",
    ("数列", "等差数列"): "等差数列与等比数列",
    ("数列", "等比数列"): "等差数列与等比数列",
    ("数列", "数列求和"): "数列求和",
    ("数列", "数学归纳法"): "数学归纳法与数列极限",
    ("数列", "数列的极限"): "数学归纳法与数列极限",
    ("导数", "导数的概念及意义"): "导数的概念、几何意义与运算",
    ("导数", "导数的运算"): "导数的概念、几何意义与运算",
    ("导数", "导数与单调性"): "导数与函数单调性",
    ("导数", "导数与极值、最值"): "导数与极值、最值",
    ("导数", "导数与方程、不等式"): "导数与方程、不等式综合",
    ("平面向量", "向量的概念和线性运算"): "平面向量的概念及其线性运算",
    ("平面向量", "共线与基底表示"): "平面向量基本定理及坐标表示",
    ("平面向量", "向量的坐标表示"): "平面向量基本定理及坐标表示",
    ("平面向量", "向量的数量积"): "平面向量的数量积",
    ("平面向量", "向量的应用"): "平面向量的应用",
    ("计数原理", "乘法原理与加法原理"): "分类加法计数原理与分步乘法计数原理",
    ("计数原理", "排列与组合"): "排列与组合",
    ("计数原理", "二项式定理"): "二项式定理",
    ("概率统计", "随机现象与样本空间"): "随机事件与概率",
    ("概率统计", "古典概率"): "古典概型",
    ("概率统计", "随机事件的独立性"): "事件的相互独立性",
    ("概率统计", "条件概率与全概率公式"): "条件概率与全概率公式",
    ("概率统计", "随机变量的分布与特征"): "随机变量及其分布",
    ("概率统计", "二项分布与超几何分布"): "二项分布与超几何分布",
    ("概率统计", "正态分布"): "正态分布",
    ("概率统计", "总体与样本"): "总体与样本",
    ("概率统计", "统计图表与数字特征"): "统计图表与样本数据的数字特征",
    ("概率统计", "成对数据的相关分析"): "成对数据的统计相关性",
    ("概率统计", "一元线性回归分析"): "一元线性回归模型",
    ("概率统计", "2×2 列联表"): "独立性检验",
    ("其他", "初等方程与不等式"): "相等关系与不等关系",
    ("其他", "平面几何"): "平面几何基本定理",
    ("其他", "矩阵与行列式"): "矩阵与行列式",
    # The sole source item with this label is a new-definition operation problem.
    ("其他", "课外拓展"): "抽象函数与新定义函数",
}

QUESTION_TYPES = {
    "single": "multiple_choice_question",
    "multiple": "multiple_choice_question",
    "choice": "multiple_choice_question",
    "fill": "short_answer_question",
    "answer": "essay_question",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL question bank with useful line diagnostics."""
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Line {line_number} is not a JSON object")
            rows.append(value)
    return rows


def unique(values: Iterable[str]) -> list[str]:
    """Return nonempty values in first-seen order."""
    return list(dict.fromkeys(value for value in values if value))


def normalized_knowledge(question: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return canonical and source labels, rejecting unmapped source values."""
    canonical = []
    source = []
    for item in question.get("knowledge_l2") or []:
        key = (item.get("l1"), item.get("l2"))
        if key not in SYLLABUS_KNOWLEDGE_MAP:
            raise ValueError(
                f"Unmapped knowledge label {key!r} in {question.get('id')}"
            )
        source.append(f"{key[0]}/{key[1]}")
        canonical.append(SYLLABUS_KNOWLEDGE_MAP[key])
    if not canonical:
        raise ValueError(f"Question has no knowledge label: {question.get('id')}")
    return unique(canonical), unique(source)


def stable_id(prefix: str, source_id: str) -> str:
    """Build a compact deterministic Mock Canvas identifier."""
    digest = hashlib.sha256(source_id.encode()).hexdigest()[:20]
    return f"{prefix}_{digest}"


def correct_choice(question: dict[str, Any], choices: dict[str, str]) -> str | None:
    """Return a Canvas-compatible single choice key when one is available."""
    return single_correct_choice(question.get("answer"), choices)


def convert_question(question: dict[str, Any], quiz_id: str) -> dict[str, Any]:
    """Convert one source question while preserving provenance metadata."""
    answer = question.get("answer")
    if not str(answer or "").strip():
        raise ValueError(f"Question has no reference answer: {question.get('id')}")
    canonical, source_labels = normalized_knowledge(question)
    choices = {
        str(item["key"]): str(item["content"])
        for item in question.get("options") or []
        if item.get("key") and item.get("content") is not None
    }
    source_id = str(question["id"])
    analysis = question.get("analysis")
    review_reasons = ["source_score_missing"]
    if question.get("has_image"):
        review_reasons.append("image_asset_missing")
    if not answer:
        review_reasons.append("answer_missing")
    if question.get("type") in {"single", "multiple", "choice"} and not choices:
        review_reasons.append("choice_options_missing")
    return {
        "question_id": stable_id(f"{quiz_id}_q", source_id),
        "kc": "；".join(canonical),
        "knowledge_points": canonical,
        "source_knowledge_labels": source_labels,
        "text": str(question.get("stem") or ""),
        "choices": choices,
        "correct_choice": correct_choice(question, choices),
        "question_type": QUESTION_TYPES[question["type"]],
        "points_possible": None,
        "reference_answer": str(answer) if answer is not None else None,
        "reference_analysis": str(analysis) if analysis is not None else None,
        "review_status": "needs_review",
        "review_reasons": review_reasons,
        "source_number": str(question.get("number") or "") or None,
        "source_section": question.get("source_exam_type"),
        "source_line": None,
        "assets": [],
        "source_question_id": source_id,
        "source_name": question.get("source_name"),
        "source_year": question.get("source_year"),
        "difficulty_level": question.get("difficulty_level"),
        "difficulty_score": question.get("difficulty_score"),
        "curriculum_semester_pep": question.get("curriculum_semester_pep"),
        "curriculum_semester_shanghai": question.get("curriculum_semester_shanghai"),
    }


def selected_rows(
    rows: list[dict[str, Any]], curriculum: str, semester: str | None
) -> list[dict[str, Any]]:
    """Filter by one exact recommended-semester value when requested."""
    if semester is None:
        return rows
    field = f"curriculum_semester_{curriculum}"
    selected = [row for row in rows if row.get(field) == semester]
    if not selected:
        available = sorted({str(row.get(field)) for row in rows})
        raise ValueError(
            f"No questions match {field}={semester!r}; available values: {available}"
        )
    return selected


def build_database(
    rows: list[dict[str, Any]], *, course_id: str, course_name: str
) -> dict[str, Any]:
    """Build an empty-state EduAgent/Mock Canvas database with quizzes."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["document_id"])].append(row)
    quizzes = {}
    for document_id, questions in sorted(grouped.items()):
        quiz_id = stable_id("quiz_shanghai_math", document_id)
        converted = [convert_question(question, quiz_id) for question in questions]
        focus = unique(
            knowledge
            for question in converted
            for knowledge in question["knowledge_points"]
        )
        source_names = unique(
            str(question.get("source_name") or "") for question in questions
        )
        quizzes[quiz_id] = {
            "quiz_id": quiz_id,
            "course_id": course_id,
            "title": source_names[0] if source_names else document_id,
            "week": 0,
            "kc_focus": focus,
            "questions": converted,
            "max_score": None,
            "review_status": "needs_review",
            "source_document": document_id,
            "source_files": [],
            "source_markdown": None,
            "answer_candidates": [],
            "answer_documents": [],
        }
    return {
        "students": {},
        "sessions": {},
        "assignments": {},
        "enrollments": {},
        "assignment_records": {},
        "quiz_records": quizzes,
        "quiz_attempts": {},
        "slide_outlines": {
            course_id: {
                "course_id": course_id,
                "course_name": course_name,
                "total_weeks": 0,
                "weeks": [],
            }
        },
        "messages": {},
        "advisor_flags": {},
        "created_quizzes": {},
        "course_quizzes": {},
        "announcements": {},
        "grade_submissions": {},
        "pages": {},
        "rubrics": {},
        "modules": {},
        "calendar_events": {},
        "slide_decks": {},
        "grading_records": {},
        "curriculum_plans": {},
        "research_notes": {},
        "presentations": {},
    }


def build_report(
    rows: list[dict[str, Any]], database: dict[str, Any], *, curriculum: str
) -> dict[str, Any]:
    """Return a compact, machine-readable conversion audit."""
    questions = [
        question
        for quiz in database["quiz_records"].values()
        for question in quiz["questions"]
    ]
    reasons = Counter(
        reason for question in questions for reason in question["review_reasons"]
    )
    canonical = Counter(
        knowledge
        for question in questions
        for knowledge in question["knowledge_points"]
    )
    source_labels = {
        (item["l1"], item["l2"])
        for row in rows
        for item in row.get("knowledge_l2") or []
    }
    return {
        "questions": len(questions),
        "quizzes": len(database["quiz_records"]),
        "curriculum": curriculum,
        "source_labels": len(source_labels),
        "mapped_source_labels": len(source_labels),
        "canonical_knowledge_points_used": len(canonical),
        "review_reasons": dict(sorted(reasons.items())),
        "canonical_question_counts": dict(sorted(canonical.items())),
    }


def write_json(path: Path, value: Any) -> None:
    """Write stable, readable UTF-8 JSON without overwriting existing output."""
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--curriculum", choices=("shanghai", "pep"), default="shanghai")
    parser.add_argument(
        "--semester",
        help="Exact curriculum semester value; omit to include the full bank",
    )
    parser.add_argument("--course-id", default="SHANGHAI_HIGH_SCHOOL_MATH")
    parser.add_argument("--course-name", default="上海高中数学代数题库")
    return parser.parse_args()


def main() -> None:
    """Build the Mock Canvas database and optional audit report."""
    args = parse_args()
    rows = selected_rows(read_jsonl(args.source), args.curriculum, args.semester)
    database = build_database(
        rows, course_id=args.course_id, course_name=args.course_name
    )
    report = build_report(rows, database, curriculum=args.curriculum)
    write_json(args.output, database)
    write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
