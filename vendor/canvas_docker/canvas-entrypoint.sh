#!/usr/bin/env bash
set -euo pipefail
cd "${APP_HOME:-/usr/src/app}"
export PATH="$PWD/bin:$PATH"
# Prefer TeachAgentBench's domain default, preserving any local configuration.
for config_file in /teachagent/canvas_docker/canvas-config/domain.yml docker-compose/config/*.yml; do
  if [ ! -e "config/$(basename "$config_file")" ]; then
    cp "$config_file" config/
  fi
done
exec "$@"
