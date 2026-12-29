#!/usr/bin/env python3
"""Seed or export local Canvas using REST alone. Run in the Compose runner.

docker compose run --rm runner python scripts/seed_canvas_rest.py --execute
Add --export for read-only export. Set EDU_CANVAS_TOKEN in the local .env.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from html import escape, unescape
from pathlib import Path
from urllib.parse import urlsplit

from requests import HTTPError

from tau2.domains.edu_agent.tools.canvas_http_tools import (
    CanvasHTTPClient,
    question_payload,
)
from tau2.domains.edu_agent.utils import CANVAS_TOKEN, CANVAS_URL

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/tau2/domains/edu_agent"
OUTPUT = ROOT / "data/constructions/artifacts/canvas-runtime"
FIELDS = ("students", "enrollments", "assignment_records", "quiz_records")
HISTORY = {"include[]": ["submission_history"]}


def quiz_item(q: dict) -> dict:
    """Use native multiple answers only for an unambiguous list of choice labels."""
    data = question_payload(q)
    data["question_name"] = q.get("question_name") or q["question_id"]
    data["question_text"] = escape(q["text"]).replace("\n", "<br>")
    if data["question_type"] == "multiple_choice_question" and not any(
        a["weight"] == 100 for a in data["answers"]
    ):
        labels = q.get("choices") or {}
        key = (q.get("reference_answer") or "").strip()
        if not key or len(set(key)) != len(key) or not set(key) <= labels.keys():
            raise ValueError(f"Missing or ambiguous choice key for {q['question_id']}")
        if len(key) > 1:
            data["question_type"] = "multiple_answers_question"
        for label, answer in zip(labels, data["answers"], strict=True):
            answer["weight"] = 100 if label in set(key) else 0
    return data


def body(entry: dict) -> str:
    """Render only student-visible fields as escaped Canvas HTML."""
    text = entry.get("body") or entry.get("submission_body")
    if not text:
        text = "\n\n".join(
            f"{item['item_number']}. {item['question']}\n{item['student_answer']}"
            for item in entry.get("grading_items") or []
        )
    if entry.get("correction"):
        text = f"{text}\n订正：{entry['correction']}".lstrip("\n")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return f"<pre>{escape(text)}</pre>" if text.strip() else ""


def timestamp(value: str) -> datetime:
    """Normalize to Canvas history's whole-second precision."""
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise ValueError("A submission timestamp requires a timezone")
    return instant.astimezone(timezone.utc).replace(microsecond=0)


def attempts(row: dict) -> list[dict]:
    """Normalize one student record and reject timestamps Canvas would merge."""
    entries = row.get("submission_history") or row.get("submissions")
    if not entries:
        entries = [row] if body(row) else []
    result = []
    for entry in sorted(entries, key=lambda e: timestamp(e["submitted_at"])):
        when = timestamp(entry["submitted_at"]).isoformat()
        html = body(entry)
        if not html or (result and result[-1]["submitted_at"] == when):
            raise ValueError("Attempts require text and distinct submission seconds")
        score = entry.get(
            "score", row.get("score") if len(result) == len(entries) - 1 else None
        )
        result.append({"body": html, "submitted_at": when, "score": score})
    return result


def read_submission(api, path):
    """Ignore Canvas placeholders and grades carried over from prior attempts."""
    current = api.get(path, HISTORY)
    history = []
    for entry in current["submission_history"]:
        if entry.get("submitted_at"):
            history.append(
                {
                    "body": unescape(entry.get("body") or ""),
                    "submitted_at": timestamp(entry["submitted_at"]).isoformat(),
                    "score": entry.get("score")
                    if entry.get("grade_matches_current_submission", True)
                    else None,
                }
            )
    if len(history) != (current.get("attempt") or 0):
        raise ValueError(f"Incomplete Canvas history at {path}")
    return current, history


def submit(api, path, user_id, row):
    """Append only to an exact prefix. Resume a final interrupted grading request."""
    expected = attempts(row)
    if not expected and row.get("score") is None:
        return
    target = f"{path}/{user_id}"
    current, saved = read_submission(api, target)
    if len(saved) > len(expected):
        raise ValueError(f"Unexpected Canvas attempts at {target}")
    if not expected:
        if current.get("score") != row["score"]:
            api.put(target, {"submission": {"posted_grade": str(row["score"])}})
            if api.get(target).get("score") != row["score"]:
                raise ValueError(f"Grade readback failed at {target}")
        return

    verified = []
    for index, entry in enumerate(expected):
        score = entry["score"]
        normalized = {**entry, "body": unescape(entry["body"])}
        verified.append(normalized)
        if index < len(saved):
            found = saved[index]
            if found == normalized:
                continue
            if index != len(saved) - 1 or found != {**normalized, "score": None}:
                raise ValueError(f"Conflicting attempt {index + 1} at {target}")
        else:
            api.post(
                path,
                {
                    "submission": {
                        "user_id": user_id,
                        "submission_type": "online_text_entry",
                        "submitted_at": entry["submitted_at"],
                        "body": entry["body"],
                    }
                },
            )
        if score is not None:
            api.put(target, {"submission": {"posted_grade": str(score)}})
        _, saved = read_submission(api, target)
        if saved != verified:
            raise ValueError(f"Attempt readback failed at {target}")


def lookup(api, path, kind, sis):
    """Canvas accepts hex-encoded SIS IDs, including reserved path characters."""
    try:
        return api.get(f"{path}/hex:sis_{kind}_id:{sis.encode().hex()}")
    except HTTPError as error:
        if error.response.status_code != 404:
            raise
        return None


def all_rows(api, path, params=None):
    """Read every page, including large quiz collections."""
    return api.paginate(path, params, max_pages=None)


def question_signature(item):
    """Compare meaningful fields independently of Canvas-generated answer IDs."""
    return (
        item["question_type"],
        item["points_possible"],
        unescape(re.sub(r"<br\s*/?>", "\n", item["question_text"])),
        [(a["text"], a["weight"]) for a in item.get("answers") or []],
    )


def seed_quiz(api, course, key, row, existing, ids, previous):
    """Classic quizzes lack SIS IDs. Use a stable description marker and question names."""
    path = f"/courses/{course}/quizzes"
    marker = f"TeachAgentBench:{ids['sis_prefix']}:{key}"
    prior_id = previous.get("quizzes", {}).get(key)
    matches = [
        q
        for q in existing
        if unescape(q.get("description") or "") == marker
        or (
            q["id"] == prior_id
            and q["title"] == row["title"]
            and q["quiz_type"] == "practice_quiz"
        )
    ]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous Canvas quiz for {key}")
    quiz = matches[0] if matches else None
    if not quiz:
        quiz = api.post(
            path,
            {
                "quiz": {
                    "title": row["title"],
                    "quiz_type": "practice_quiz",
                    "description": escape(marker),
                    "published": False,
                }
            },
        )
    ids["quizzes"][key] = quiz["id"]
    path += f"/{quiz['id']}"
    questions = f"{path}/questions"
    items = all_rows(api, questions)
    saved = {q["question_name"]: q for q in items}
    if len(saved) != len(items):
        raise ValueError(f"Duplicate Canvas question names in {key}")
    mapping = ids["quiz_questions"][key] = {}
    for q in row.get("questions", []):
        data = quiz_item(q)
        found = saved.get(data["question_name"])
        needs_edit = not found or question_signature(found) != question_signature(data)
        if needs_edit and quiz["published"]:
            if not quiz.get("unpublishable"):
                raise ValueError(
                    f"Canvas cannot republish quiz {key} with existing attempts"
                )
            quiz = api.put(
                path, {"quiz": {"published": False, "notify_of_update": False}}
            )
            if quiz["published"]:
                raise ValueError(f"Unable to edit published quiz {key}")
        if not found:
            found = api.post(questions, {"question": data})
        elif needs_edit:
            found = api.put(f"{questions}/{found['id']}", {"question": data})
        if question_signature(found) != question_signature(data):
            raise ValueError(f"Quiz question mismatch in {key}: {q['question_id']}")
        mapping[q["question_id"]] = found["id"]
    if not quiz["published"] or quiz["title"] != row["title"]:
        api.put(
            path,
            {
                "quiz": {
                    "published": True,
                    "title": row["title"],
                    "notify_of_update": False,
                }
            },
        )


def seed(api, source, account, prefix, previous=None):
    """Create namespaced resources and replay submissions using a grading account."""
    ids = {
        k: {}
        for k in ("courses", "students", "assignments", "quizzes", "quiz_questions")
    }
    ids.update(
        schema_version="1.0",
        account_id=account,
        sis_prefix=prefix,
        source_sha256=hashlib.sha256(
            json.dumps(source, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest(),
        unsupported_snapshot_fields=sorted(source.keys() - set(FIELDS)),
    )
    previous = previous or {}
    if previous.get("sis_prefix") != prefix or previous.get("account_id") != account:
        previous = {}
    teacher = api.get("/users/self")["id"]
    for key, row in source["students"].items():
        sis = f"{prefix}:{key}"
        student = lookup(api, "/users", "user", sis) or api.post(
            f"/accounts/{account}/users",
            {
                "user": {"name": row["name"], "skip_registration": True},
                "pseudonym": {"unique_id": f"{prefix}.{key}", "sis_user_id": sis},
            },
        )
        ids["students"][key] = student["id"]

    enrollments = {}
    for row in source["enrollments"].values():
        key = row["course_id"]
        if key not in ids["courses"]:
            sis = f"{prefix}:{key}"
            course = lookup(api, "/courses", "course", sis) or api.post(
                f"/accounts/{account}/courses",
                {
                    "course": {
                        "sis_course_id": sis,
                        "name": row.get("course_name", key),
                        "course_code": key,
                    },
                    "offer": True,
                },
            )
            if course["account_id"] != account:
                raise ValueError(f"Course {key} belongs to another account")
            ids["courses"][key] = course["id"]
            enrollments[key] = {
                (e["user_id"], e["type"]): e["enrollment_state"]
                for e in all_rows(api, f"/courses/{course['id']}/enrollments")
            }
        for user, kind, state in [
            (teacher, "TeacherEnrollment", "active"),
            (
                ids["students"][row["student_id"]],
                "StudentEnrollment",
                row.get("enrollment_state", "active"),
            ),
        ]:
            if enrollments[key].get((user, kind)) != state:
                api.post(
                    f"/courses/{ids['courses'][key]}/enrollments",
                    {
                        "enrollment": {
                            "user_id": user,
                            "type": kind,
                            "enrollment_state": state,
                            "notify": False,
                        }
                    },
                )
                enrollments[key][user, kind] = state

    for row in source["assignment_records"].values():
        key = row["assignment_id"]
        path = f"/courses/{ids['courses'][row['course_id']]}/assignments"
        if key not in ids["assignments"]:
            sis = f"{prefix}:{key}"
            assignment = lookup(api, path, "assignment", sis) or api.post(
                path,
                {
                    "assignment": {
                        "sis_assignment_id": sis,
                        "name": row["title"],
                        "published": True,
                        "points_possible": row.get("max_score", 100),
                        "grading_type": "points",
                        "submission_types": ["online_text_entry"],
                    }
                },
            )
            if assignment.get("sis_assignment_id") != sis:
                raise ValueError(f"Assignment SIS ID not persisted for {key}")
            ids["assignments"][key] = assignment["id"]
        submit(
            api,
            f"{path}/{ids['assignments'][key]}/submissions",
            ids["students"][row["student_id"]],
            row,
        )

    quizzes = {}
    for key, row in source["quiz_records"].items():
        course = ids["courses"][row["course_id"]]
        if course not in quizzes:
            quizzes[course] = all_rows(api, f"/courses/{course}/quizzes")
        prior = (
            previous
            if previous.get("courses", {}).get(row["course_id"]) == course
            else {}
        )
        seed_quiz(api, course, key, row, quizzes[course], ids, prior)
    return ids


def export(api, source, account, prefix):
    """Read native Canvas resources, including work created after the seed."""
    courses = {}
    for key in sorted({r["course_id"] for r in source["enrollments"].values()}):
        course = lookup(api, "/courses", "course", f"{prefix}:{key}")
        if not course or course["account_id"] != account:
            raise ValueError(f"Missing course in account {account}: {key}")
        path = f"/courses/{course['id']}"
        data = courses[key] = {"canvas_id": course["id"], "name": course["name"]}
        for collection in ("enrollments", "assignments", "quizzes"):
            data[collection] = all_rows(api, f"{path}/{collection}")
        for assignment in data["assignments"]:
            assignment["submissions"] = all_rows(
                api, f"{path}/assignments/{assignment['id']}/submissions", HISTORY
            )
        for quiz in data["quizzes"]:
            quiz["questions"] = all_rows(api, f"{path}/quizzes/{quiz['id']}/questions")
        data["pages"] = all_rows(api, f"{path}/pages", {"include[]": ["body"]})
        data["announcements"] = all_rows(
            api, f"{path}/discussion_topics", {"only_announcements": True}
        )
    return {
        "schema_version": "1.0",
        "account_id": account,
        "sis_prefix": prefix,
        "courses": courses,
    }


def main():
    """Validate before any writes and atomically save the ID map or export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=DATASET / "fixtures/canvas/seed_manifest.json"
    )
    parser.add_argument("--id-map", type=Path, default=OUTPUT / "canvas_id_map.json")
    parser.add_argument("--output", type=Path, default=OUTPUT / "canvas_export.json")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    source = json.loads(
        (args.manifest.parent / manifest["source"]).read_text(encoding="utf-8")
    )
    account = int(manifest.get("account_id", 1))
    prefix = manifest.get("sis_prefix", "teachagentbench")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", prefix):
        parser.error("Invalid SIS prefix")
    for field in FIELDS:
        if not isinstance(source.get(field), dict):
            parser.error(f"Expected an object for {field}")
    counts = {k: len(source[k]) for k in FIELDS}
    if not args.export:
        students = source["students"]
        enrolled = {
            (r["course_id"], r["student_id"]) for r in source["enrollments"].values()
        }
        courses = {c for c, _ in enrolled}
        if any(s not in students for _, s in enrolled):
            parser.error("Enrollment references an unknown student")
        assignments = {}
        records = set()
        for row in source["assignment_records"].values():
            if (row["course_id"], row["student_id"]) not in enrolled:
                parser.error("Assignment student is not enrolled in the course")
            pair = (row["assignment_id"], row["student_id"])
            if pair in records:
                parser.error("Use one submission_history per assignment and student")
            records.add(pair)
            metadata = (row["course_id"], row["title"], row.get("max_score", 100))
            if assignments.setdefault(row["assignment_id"], metadata) != metadata:
                parser.error("Inconsistent assignment metadata")
        counts["attempts"] = sum(
            len(attempts(row)) for row in source["assignment_records"].values()
        )
        counts["questions"] = 0
        for quiz in source["quiz_records"].values():
            if quiz["course_id"] not in courses:
                parser.error("Quiz references an unknown course")
            questions = quiz.get("questions", [])
            counts["questions"] += len(questions)
            names = {quiz_item(q)["question_name"] for q in questions}
            if len(names) != len(questions):
                parser.error("Duplicate question names in a quiz")
    target = args.output if args.export else args.id_map
    print(
        json.dumps(
            {
                "action": "export" if args.export else "seed",
                "execute": args.execute,
                "target": str(target),
                **counts,
            }
        )
    )
    if not args.execute:
        return
    url = urlsplit(CANVAS_URL)
    if url.scheme not in ("http", "https") or url.hostname not in (
        "localhost",
        "127.0.0.1",
        "::1",
        "canvas",
    ):
        parser.error("Only a local Canvas URL is supported")
    if not CANVAS_TOKEN:
        parser.error("Set EDU_CANVAS_TOKEN for the local Canvas administrator")
    api = CanvasHTTPClient(CANVAS_URL, CANVAS_TOKEN, resolve_fixture_ids=False)
    api.session.max_redirects = 0
    api.session.trust_env = False
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.export:
        result = export(api, source, account, prefix)
    else:
        prior = (
            json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
        )
        result = seed(api, source, account, prefix, prior)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, target)


if __name__ == "__main__":
    main()
