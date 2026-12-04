# Canvas development stack

The root Compose file extends the pinned official Canvas repository's `docker-compose.yml`.
It provides `canvas`, `canvas-jobs`, PostgreSQL and Redis, plus the Python `runner`.
Services use project-scoped volumes. The web port binds only to `127.0.0.1:10001`.

## Build and initialize

Run these commands at the TeachAgentBench repository root:

```bash
git submodule update --init --recursive
docker compose build runner
docker compose --profile setup run --rm canvas-init
docker compose --profile canvas up -d canvas canvas-jobs
```

`canvas-init` installs Canvas's Ruby and JavaScript dependencies, compiles its
assets, creates the database, and invokes Canvas's `db:initial_setup`. It can take
substantial time and disk space. It does not drop databases or remove volumes.
Re-run it explicitly when an upstream update requires migrations or asset builds.
The runner defaults to mock LMS mode and does not need the Canvas services.

Open <http://localhost:10001>. Local development credentials default to
`teacher@teachagentbench.local` / `teachagentbench-local`. Override these before
initialization in `.env` using `CANVAS_ADMIN_EMAIL`, `CANVAS_ADMIN_PASSWORD`,
`CANVAS_POSTGRES_PASSWORD`, and `CANVAS_ENCRYPTION_KEY`. These defaults are only
for the loopback-bound development instance; this is not a production deployment.
`CANVAS_PORT` and `CANVAS_PUBLIC_HOST` control the local port and Canvas host name.

## Seed and export

The importer is `vendor/canvas_docker/snapshot.rb` in TeachAgentBench.
The adapter directory is mounted read-only at `/teachagent/canvas_docker`;
`rails runner /teachagent/canvas_docker/run_snapshot.rb` loads the official
Canvas application and invokes the external adapter without patching its source.
The host-side command uses Docker Compose to execute it within Rails:

```bash
python3 scripts/seed_canvas.py                         # validate and show plan
python3 scripts/seed_canvas.py --execute               # import synthetic fixtures
python3 scripts/seed_canvas.py --export --execute      # export current course state
```

The dataset's `fixtures/canvas/seed_manifest.json` selects the snapshot, root
account ID and SIS prefix. The importer creates namespaced SIS IDs for courses,
users and assignments, and migration IDs for quizzes/questions. Re-running seed
updates those records without duplicating them. It does not delete agent-created
records, so it is not a per-task reset. Use a separate Compose project and data
volume for independent real-Canvas experiments.

The generated `data/simulations/canvas_id_map.json` maps benchmark IDs to Canvas
IDs, including `courses`, `students`, `assignments`, `quizzes`, and nested
`quiz_questions`. The HTTP toolkit consumes this file. The export command writes
`data/simulations/canvas_export.json` with current enrollments, assignments,
submissions, quizzes, questions, pages and announcements from benchmark courses.
The dataset submodule is mounted read-only and remains unchanged.

This baseline imports course enrollment, assignment scores and quiz definitions.
TeachArena-specific attendance histories, cognitive profiles, quiz attempts,
messages, slides and analytics are not equivalent to native Canvas records; the
ID map lists those unsupported snapshot fields. Real Canvas runs therefore are
not score-equivalent to the released mock benchmark. The evaluator explicitly
rejects real-Canvas replay until isolated reset/export scoring is implemented.

To exercise the HTTP tools against Canvas, create a token in the local Canvas
account's **Settings → New Access Token** and set `EDU_CANVAS_TOKEN` in `.env`.
Use `EDU_CANVAS_MODE=real` for that experiment. The token is not stored in the
dataset, ID map, source tree, or container image.

## Validation and troubleshooting

```bash
docker compose --profile canvas --profile setup config --quiet
docker compose run --rm runner python scripts/run_benchmark.py --help
docker compose --profile canvas logs --tail=100 canvas canvas-jobs
```

The upstream Canvas image is a development base image; application code is bind
mounted at `/workspace/vendor/canvas-lms`, with the parent Git metadata mounted read-only at `/workspace/.git` so the submodule gitfile remains valid. Gems, Node dependencies and generated assets use named volumes.
Always finish `canvas-init` before starting web/jobs. Failure to download the
upstream image, OS packages, Ruby gems or JavaScript dependencies is an
infrastructure failure, not a successful Canvas validation.

On a Mac whose Docker daemon reports `http.docker.internal:3128` as its proxy,
container network requests may require that proxy explicitly. A tested build
invocation for this machine is:

```bash
docker compose build --build-arg HTTP_PROXY=http://http.docker.internal:3128 --build-arg HTTPS_PROXY=http://http.docker.internal:3128 runner
docker compose --profile setup build --build-arg HTTP_PROXY=http://http.docker.internal:3128 --build-arg HTTPS_PROXY=http://http.docker.internal:3128 canvas-init
```

Use the same proxy as container environment variables for `canvas-init` only if
its dependency download steps also require it. These are build/runtime options,
not changes to the host's system proxy.

## Official repository pin and external adapter

Canvas is pinned to upstream commit `1c9f0bb8013ed69c4f2efe11fd483025469b7e6c`.
The former fork only added the seed/export adapter and its specs; both now live
in `vendor/canvas_docker/`. The application version and database schema are
unchanged by this migration. Existing database volumes do not need reinitialization.
This is a logical JSON export, not a full PostgreSQL/attachment backup.

For an existing checkout after updating TeachAgentBench:

```bash
git submodule sync -- vendor/canvas-lms
git submodule update --init vendor/canvas-lms
```

Recreate running Canvas services to pick up the relocated adapter mount.
Do not use `down -v`; that would delete persistent data.

When the Canvas test database and dependencies are configured, the moved Rails
integration specs can run from outside the Canvas source tree:

```bash
docker compose --profile canvas run --rm --no-deps -e RAILS_ENV=test canvas \
  bundle exec rspec /teachagent/canvas_docker/spec/snapshot_spec.rb
```

Old TeachAgentBench revisions and branches still pin the former fork commit.
Deleting that remote does not rewrite their history; use a revision containing
this migration for fresh clones. This migration does not complete missing real
Canvas scoring, per-task reset, or imported-exam support described above.
