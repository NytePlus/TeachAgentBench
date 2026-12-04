#!/usr/bin/env bash
set -euo pipefail
cd "${APP_HOME:-/usr/src/app}"
export PATH="$PWD/bin:$PATH"
./script/install_assets.sh
# Creation and migration are explicit. Never drop/reset existing volumes.
bundle exec rake db:create db:initial_setup
