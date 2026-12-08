"""Versioned Hugging Face dataset loading at tau2's native domain data path."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

from tau2.data_model.tasks import Task
from tau2.utils import DATA_DIR

STAGES = ("stage2_teaching_workflows",)
DEFAULT_REPO_ID = "NytePlus/TeachAgentBench"


def dataset_root() -> Path:
    """Return the submodule path, or an explicitly configured HF snapshot."""
    return Path(
        os.getenv("TEACHAGENT_DATASET_PATH", str(DATA_DIR / "tau2/domains/edu_agent"))
    ).resolve()


def dataset_path() -> Path:
    """Compatibility name used by the education rubric loaders."""
    return dataset_root()


def _read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file missing: {path}. Run git submodule update --init "
            "data/tau2/domains/edu_agent, or scripts/download_dataset.py."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest(root: Optional[Path] = None) -> dict:
    """Read and validate the dataset version and declared stage files."""
    root = Path(root) if root is not None else dataset_root()
    manifest = _read_json(root / "manifest.json")
    if manifest.get("schema_version") != "1.0":
        raise ValueError(
            f"Unsupported dataset schema: {manifest.get('schema_version')!r}"
        )
    if not manifest.get("dataset_version"):
        raise ValueError("Dataset manifest requires dataset_version")
    if set(manifest.get("stages", {})) != set(STAGES):
        raise ValueError("Dataset manifest must declare only stage2_teaching_workflows")
    return manifest


def load_tasks(
    stage: str = "stage2_teaching_workflows",
    task_split_name: Optional[str] = None,
    *,
    root: Optional[Path] = None,
) -> list[Task]:
    """Load a verified stage; base/test mean the full published evaluation set."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES}")
    if task_split_name not in (None, "base", "test"):
        raise ValueError(f"Unknown task split {task_split_name!r}; use base or test")
    root = (Path(root) if root is not None else dataset_root()).resolve()
    entry = load_manifest(root)["stages"][stage]
    path = (root / entry["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Task path must remain inside the dataset repository")
    rows = _read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a task array in {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry.get("sha256"):
        raise ValueError(f"Checksum mismatch for {stage}; update the dataset manifest")
    if len(rows) != entry.get("num_tasks"):
        raise ValueError(f"Task count mismatch for {stage}")
    tasks = [Task.model_validate(row) for row in rows]
    ids = [task.id for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate task IDs in {stage}")
    return tasks


def validate_dataset(root: Optional[Path] = None) -> dict[str, int]:
    """Validate all tasks, fixture, policies, rubrics, and JSON schemas offline."""
    import jsonschema

    root = Path(root) if root is not None else dataset_root()
    manifest = load_manifest(root)
    jsonschema.validate(manifest, _read_json(root / "schemas/manifest.schema.json"))
    task_schema = _read_json(root / "schemas/task.schema.json")
    counts = {}
    for stage in STAGES:
        rows = _read_json(root / manifest["stages"][stage]["path"])
        for row in rows:
            jsonschema.validate(row, task_schema)
        counts[stage] = len(load_tasks(stage, root=root))
    if manifest.get("collections"):
        from tau2.data_construction.modules.construction_dataset import (
            ConstructionRecord,
        )

        record_ids = set()
        for name, entry in manifest["collections"].items():
            path = (root / entry["path"]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError(f"Collection path escapes dataset root: {name}")
            rows = _read_json(path)
            if len(rows) != entry["num_records"]:
                raise ValueError(f"Collection count mismatch: {name}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Collection checksum mismatch: {name}")
            for row in rows:
                record = ConstructionRecord.model_validate(row)
                if record.id in record_ids:
                    raise ValueError(f"Duplicate construction record ID: {record.id}")
                record_ids.add(record.id)
                for relative in (
                    record.audit.result,
                    record.audit.conversation,
                    record.audit.critics,
                ):
                    if relative and not (root / relative).is_file():
                        raise FileNotFoundError(
                            f"Missing construction audit for {record.id}: {relative}"
                        )
            counts[name] = len(rows)
    _read_json(root / "fixtures/mock_lms/environment_db.json")
    _read_json(root / "fixtures/canvas/seed_manifest.json")
    for name in ("teacher.md",):
        if not (root / "policies" / name).read_text(encoding="utf-8").strip():
            raise ValueError(f"Empty policy: {name}")
    for name in ("content_quality_evaluation_prompt_v2.md",):
        if not (root / "skills" / name).is_file():
            raise FileNotFoundError(f"Missing rubric: {name}")
    return counts


def download_dataset(repo_id: str, revision: str, output: Path) -> Path:
    """Download an immutable HF revision into a separate snapshot directory."""
    import re

    from huggingface_hub import snapshot_download

    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            "Use a full 40-character dataset commit SHA for reproducibility"
        )
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Download target must be empty: {output}")
    snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=revision, local_dir=output
    )
    validate_dataset(output)
    return output
