"""The seed/export launcher loads an external adapter, without patching Canvas."""

import importlib.util
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("export", [False, True])
def test_seed_export_uses_external_adapter(tmp_path, monkeypatch, capsys, export):
    script = Path(__file__).resolve().parents[2] / "scripts/seed_canvas.py"
    spec = importlib.util.spec_from_file_location("seed_canvas_adapter", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    snapshot = dataset / "snapshot.json"
    snapshot.write_text(
        json.dumps(
            {
                "students": {},
                "enrollments": {},
                "assignment_records": {},
                "quiz_records": {},
            }
        )
    )
    manifest = dataset / "manifest.json"
    manifest.write_text(json.dumps({"source": "snapshot.json"}))
    output = tmp_path / "output"
    monkeypatch.setattr(module, "DATASET", dataset)
    monkeypatch.setattr(module, "OUTPUT", output)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    argv = [str(script), "--manifest", str(manifest), "--execute"]
    if export:
        argv.append("--export")
    monkeypatch.setattr("sys.argv", argv)
    calls = []
    monkeypatch.setattr(
        module.subprocess, "run", lambda *a, **kw: calls.append((a, kw))
    )
    module.main()
    command = calls[0][0][0]
    assert command[-5:] == [
        "bundle",
        "exec",
        "rails",
        "runner",
        "/teachagent/canvas_docker/run_snapshot.rb",
    ]
    action = "export" if export else "seed"
    assert f"TEACHAGENT_ACTION={action}" in command
    assert "TEACHAGENT_SNAPSHOT=/teachagent/dataset/snapshot.json" in command
    assert calls[0][1] == {"cwd": tmp_path, "check": True}
    assert json.loads(capsys.readouterr().out)["action"] == action


def test_adapter_is_mounted_and_uses_no_fork_files():
    root = Path(__file__).resolve().parents[2]
    compose = (root / "docker-compose.yml").read_text()
    assert "./vendor/canvas_docker:/teachagent/canvas_docker:ro" in compose
    runner = root / "vendor/canvas_docker/run_snapshot.rb"
    assert 'require_relative "snapshot"' in runner.read_text()
    assert (runner.parent / "snapshot.rb").is_file()
    assert "canvas-fork" not in (root / ".gitmodules").read_text()
    assert (
        "https://github.com/instructure/canvas-lms.git"
        in (root / ".gitmodules").read_text()
    )
