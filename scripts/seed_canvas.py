#!/usr/bin/env python3
"""Plan or apply benchmark fixtures through the bundled Canvas Rails extension."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/tau2/domains/edu_agent"
OUTPUT = ROOT / "data/simulations"


def canvas_path(path: Path, host_root: Path, container_root: str) -> str:
    """Translate only paths mounted by the project's Compose configuration."""
    try:
        relative = path.resolve().relative_to(host_root.resolve())
    except ValueError as exc:
        raise ValueError(f"{path} must be inside {host_root}") from exc
    return f"{container_root}/{relative.as_posix()}"


def main() -> None:
    """Validate fixtures, print a plan, or seed/export the local Canvas stack."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=DATASET / "fixtures/canvas/seed_manifest.json"
    )
    parser.add_argument("--id-map", type=Path, default=OUTPUT / "canvas_id_map.json")
    parser.add_argument("--output", type=Path, default=OUTPUT / "canvas_export.json")
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export current Canvas state instead of seeding",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run Canvas Rails; default only validates and prints the plan",
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    snapshot = (args.manifest.parent / manifest["source"]).resolve()
    source = json.loads(snapshot.read_text(encoding="utf-8"))
    required = ("students", "enrollments", "assignment_records", "quiz_records")
    for key in required:
        if not isinstance(source.get(key), dict):
            raise ValueError(f"Fixture {key!r} must be an object")
    courses = {value["course_id"] for value in source["enrollments"].values()}
    plan = {
        "action": "export" if args.export else "seed",
        "snapshot": str(snapshot),
        "students": len(source["students"]),
        "courses": len(courses),
        "enrollments": len(source["enrollments"]),
        "assignments": len(
            {v["assignment_id"] for v in source["assignment_records"].values()}
        ),
        "quizzes": len(source["quiz_records"]),
        "id_map": str(args.id_map),
        "execute": args.execute,
    }
    command = ["docker", "compose", "--profile", "canvas", "run", "--rm", "--no-deps"]
    environment = {
        "TEACHAGENT_SNAPSHOT": canvas_path(snapshot, DATASET, "/teachagent/dataset"),
        "TEACHAGENT_ID_MAP": canvas_path(args.id_map, OUTPUT, "/teachagent/output"),
        "TEACHAGENT_EXPORT": canvas_path(args.output, OUTPUT, "/teachagent/output"),
        "TEACHAGENT_SIS_PREFIX": manifest.get("sis_prefix", "teachagentbench"),
        "TEACHAGENT_ACCOUNT_ID": str(manifest.get("account_id", 1)),
        "TEACHAGENT_ACTION": plan["action"],
    }
    for name, value in environment.items():
        command.extend(["-e", f"{name}={value}"])
    command.extend(
        [
            "canvas",
            "bundle",
            "exec",
            "rails",
            "runner",
            "require_relative 'lib/teach_agent_bench/snapshot'; TeachAgentBench::Snapshot.run_from_env",
        ]
    )
    print(json.dumps(plan, indent=2))
    if args.execute:
        args.id_map.parent.mkdir(parents=True, exist_ok=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
