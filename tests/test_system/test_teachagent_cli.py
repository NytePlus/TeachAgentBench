"""User-facing command contracts, runnable offline with the released fixture."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def run_cli(*args, dataset=None):
    env = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
    if dataset is not None:
        env["TEACHAGENT_DATASET_PATH"] = str(dataset)
    return subprocess.run(
        [sys.executable, "scripts/run_benchmark.py", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )


def test_st001_validate_published_dataset_without_api_keys():
    result = run_cli("--validate-only")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["status"] == "valid"
    assert list(payload["counts"].values()) == [137]
    assert payload["total"] == 137
    assert {
        "canvas_tutoring",
        "edu_agent",
        "airline",
        "retail",
        "telecom",
    } <= set(payload["domains"])


def test_st002_missing_dataset_reports_recovery(tmp_path):
    result = run_cli("--validate-only", dataset=tmp_path)
    assert result.returncode != 0
    assert "git submodule update --init" in result.stderr


@pytest.mark.parametrize("args", [("--stage", "2"), ("--num-tasks", "0")])
def test_st003_invalid_selection_fails_before_models(args):
    result = run_cli(*args, "--validate-only")
    assert result.returncode != 0
    assert "error:" in result.stderr


def test_st003_unknown_task_id_does_not_silently_run_zero_tasks():
    result = run_cli("--task-id", "does-not-exist", "--validate-only")
    assert result.returncode != 0
    assert "Unknown task IDs" in result.stderr
