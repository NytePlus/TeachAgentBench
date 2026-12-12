"""Offline checks for the Canvas backend startup contract."""

import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_canvas_init_only_installs_gems_before_database_setup(tmp_path):
    for relative in ("script/install_assets.sh", "bin/bundle"):
        stub = tmp_path / relative
        stub.parent.mkdir()
        stub.write_text('#!/bin/sh\necho "${0##*/} $*"\n')
        stub.chmod(0o755)

    result = subprocess.run(
        ["bash", ROOT / "vendor/canvas_docker/canvas-init.sh"],
        env={**os.environ, "APP_HOME": str(tmp_path)},
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines() == [
        "install_assets.sh -c bundle",
        "bundle exec rake db:create db:initial_setup",
    ]


def test_canvas_services_share_backend_build_and_storage():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    assert set(compose["volumes"]) == {
        "canvas_postgres",
        "canvas_redis",
        "canvas_gems",
        "canvas_bundle",
        "canvas_tmp",
        "canvas_log",
    }
    for name in ("canvas-init", "canvas", "canvas-jobs"):
        service = compose["services"][name]
        assert service["build"] == {"context": "./vendor/canvas-lms"}
        assert service["image"] == "teachagentbench-canvas:local"
        assert service["working_dir"] == "/usr/src/app"
        assert "canvas_gems:/home/docker/.gem" in service["volumes"]
        assert "canvas_bundle:/home/docker/.bundle" in service["volumes"]
        dist = service["working_dir"] + "/public/dist"
        assert dist in {mount.split(":")[0] for mount in service["tmpfs"]}
