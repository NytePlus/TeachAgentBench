#!/usr/bin/env bash
set -euo pipefail
cd "${APP_HOME:-/usr/src/app}"
export PATH="$PWD/bin:$PATH"
# Canvas's official development image deliberately excludes its source/config.
# Reuse its supplied development configuration, preserving local configuration.
for config_file in docker-compose/config/*.yml; do
  if [ ! -e "config/$(basename "$config_file")" ]; then
    cp "$config_file" config/
  fi
done
cp /teachagent/canvas_docker/canvas-config/domain.yml config/domain.yml
exec "$@"
