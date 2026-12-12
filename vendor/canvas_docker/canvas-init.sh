#!/usr/bin/env bash
set -euo pipefail
cd "${APP_HOME:-/usr/src/app}"
export PATH="$PWD/bin:$PATH"
# Only run the upstream Bundler step. The default also builds the browser UI.
./script/install_assets.sh -c bundle
# initial_setup runs db:migrate before loading accounts and notifications.
bundle exec rake db:create db:initial_setup
