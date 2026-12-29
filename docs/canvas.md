# Canvas API development stack

The root Compose file extends the pinned official Canvas repository's `docker-compose.yml`.
It provides `canvas`, `canvas-jobs`, PostgreSQL and Redis, plus the Python `runner`.
Services use project-scoped volumes. The REST API binds only to `127.0.0.1:10001`
on the host. The runner connects to `http://canvas:3000` over the Compose network.
This stack skips the browser UI, including the login page and token settings.

## Build and initialize

Run these commands at the TeachAgentBench repository root:

```bash
git submodule update --init --recursive
docker compose build runner
docker compose --profile setup build canvas-init
docker compose --profile setup run --rm canvas-init
docker compose --profile canvas up -d --wait canvas canvas-jobs
```

`canvas-init` runs only the Bundler stage of Canvas's `script/install_assets.sh`
(`-c bundle`), followed by `bundle exec rake db:create db:initial_setup`. The pinned
`lib/tasks/db_load_data.rake` runs `db:migrate` inside `db:initial_setup` before
creating the accounts, administrator and notifications. Repeating initial setup
can change the admin password and account settings. For an already initialized
database at the same pin, follow the upgrade steps below to refresh Bundler
paths without rerunning database setup.
The runner defaults to mock LMS mode and does not need the Canvas services.

Local development credentials default to
`teacher@teachagentbench.local` / `teachagentbench-local`. Override these before
initialization in `.env` using `CANVAS_ADMIN_EMAIL`, `CANVAS_ADMIN_PASSWORD`,
`CANVAS_POSTGRES_PASSWORD`, and `CANVAS_ENCRYPTION_KEY`. These defaults are only
for the loopback-bound development instance; this is not a production deployment.
`CANVAS_PORT` and `CANVAS_PUBLIC_HOST` control the local port and Canvas host name.
The entrypoint only copies missing local YAML files. If you already have a
custom `config/domain.yml`, it takes precedence over the supplied template.

## Retire old frontend volumes

For an initialized stack, run these commands from the updated checkout that
owns the stack. Reuse the existing `teachagentbench-canvas:local` image.
Compose recreates the web and job containers with the new mounts, releasing
the old volume references. Verify the services are healthy
and inspect the four names before running the optional removal.
Use the actual project prefix if you overrode `COMPOSE_PROJECT_NAME` or `-p`.

```bash
docker compose --profile setup run --rm canvas-init ./script/install_assets.sh -c bundle
docker compose --profile canvas up -d --wait canvas canvas-jobs
docker volume ls --filter label=com.docker.compose.project=teachagentbench
docker volume rm teachagentbench_canvas_yarn teachagentbench_canvas_node_modules \
  teachagentbench_canvas_assets teachagentbench_canvas_brandable_css
```

If Docker reports a volume in use, inspect its
consumers with `docker ps -a --filter volume=VOLUME_NAME`. Never use `down -v`
or a blanket prune for this cleanup.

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

The generated `data/constructions/artifacts/canvas-runtime/canvas_id_map.json` maps benchmark IDs to Canvas
IDs, including `courses`, `students`, `assignments`, `quizzes`, and nested
`quiz_questions`. The HTTP toolkit consumes this file. The export command writes
`data/constructions/artifacts/canvas-runtime/canvas_export.json` with current enrollments, assignments,
submissions, quizzes, questions, pages and announcements from benchmark courses.
The dataset submodule is mounted read-only and remains unchanged.

### Questions and submission history

The Rails importer targets Classic practice quizzes. It uses the fixture's
`question_type` and `points_possible` (one point when missing or null, zero
preserved). An omitted type means legacy multiple choice. Unknown types abort
the transaction.

| Fixture type | Canvas treatment |
| --- | --- |
| `multiple_choice_question` | Ordered choices, with weight 100 only for the keyed label |
| `short_answer_question` | One literal `reference_answer` when present, including single fill-ins |
| `essay_question` | Manual review with no generated choices or embedded solution |

The ID map lists unkeyed choice and short-answer questions as
`questions_needing_keys` pairs of quiz and question IDs. Review these before
using scores. The importer clears Canvas's inferred first-choice key. The
HTTP quiz creation tool rejects unkeyed choices before creating the quiz
because the REST parser can assign that key automatically. Native short
answers cannot assess algebraic equivalence or separate multiple blanks
from an unstructured answer string. Images, worked solutions and analysis
are not imported as quiz attachments or feedback.

Each `assignment_records` row describes one assignment and student. A single
`grading_items` list renders numbered prompts and student answers as escaped
text. The body excludes rubrics and answer keys. A score alone still creates
a grade without a fabricated text submission. The pinned snapshot may have
no homework records. To provide multiple attempts, include a
`submission_history` array on the row (`submissions` is also accepted).

```json
{
  "assignment_id": "a1", "course_id": "c1", "student_id": "s1",
  "title": "Inequalities", "max_score": 10,
  "submission_history": [
    {"submitted_at": "2026-01-01T09:00:00Z", "body": "x < 1", "score": 0},
    {"submitted_at": "2026-01-02T09:00:00Z", "correction": "x > 1", "score": 9}
  ]
}
```

Each attempt uses a timezone-qualified ISO timestamp, plain `body`
(or `submission_body`), `grading_items` or a `correction`, and an optional
score. Corrections appear as labeled text in the attempt. A missing final
score falls back to the row score. Explicit null leaves it ungraded.
Canvas grades are recorded at import time. Canvas groups versions by whole
second, so colliding timestamps fail validation. An identical history is
skipped and an exact prefix can be extended. A different body, timestamp
or score in existing history causes rollback. Use a fresh SIS prefix to
test a revised history. Serial imports only.

The importer reads back Canvas submission versions inside the transaction.
Export includes the current submission and chronological `submission_history`
with attempt numbers, sanitized HTML, times and grades. An old grade carried
forward by Canvas is suppressed when `grade_matches_current_submission`
is false. The HTTP submission tools request `include[]=submission_history`
and return native Canvas fields. Treat the export as instructor-only material.

### Remaining limitations


TeachArena-specific attendance histories, cognitive profiles, quiz attempts,
messages, slides and analytics are not equivalent to native Canvas records; the
ID map lists those unsupported snapshot fields. Real Canvas runs therefore are
not score-equivalent to the released mock benchmark. The evaluator explicitly
rejects real-Canvas replay until isolated reset/export scoring is implemented.

## Test the REST API without the UI

For a local experiment, generate a one-hour admin token in the running Rails
container. This command prints a secret. Keep it out of logs and Git.

```bash
docker compose --profile canvas exec -T canvas bundle exec rails runner '
  require "/teachagent/canvas_docker/snapshot"
  user = TeachAgentBench::Snapshot.admin_user(Account.default)
  puts user.access_tokens.create!(purpose: "TeachAgentBench local", permanent_expires_at: 1.hour.from_now).full_token
'
```

Set `EDU_CANVAS_TOKEN` to the printed value and `EDU_CANVAS_MODE=real` in the
gitignored `.env`. After seeding, verify the runner can read the teacher's courses.

```bash
docker compose run --rm runner python -c '
import os
from tau2.domains.edu_agent.tools.canvas_http_tools import CanvasHTTPClient
client = CanvasHTTPClient(os.environ["EDU_CANVAS_URL"], os.environ["EDU_CANVAS_TOKEN"])
print(len(client.paginate("/courses", {"enrollment_type": "teacher"})))
'
```

## Validation and troubleshooting

```bash
docker compose --profile canvas --profile setup config --quiet
docker compose run --rm runner python scripts/run_benchmark.py --help
docker compose --profile canvas logs --tail=100 canvas canvas-jobs
```

Compose builds the unmodified `vendor/canvas-lms/Dockerfile`. The image includes
Node, npm and Yarn. Initialization skips Canvas frontend dependencies, Webpack
and asset compilation. The source mount uses the image's `/usr/src/app` path
so new log and tmp volumes inherit writable directory permissions.
Only PostgreSQL, Redis, gems, Bundler settings,
Rails tmp and logs use named volumes. Canvas writes theme variables during
migrations and account creation. A per-container tmpfs at `public/dist` discards
those files on stop and keeps them out of the checkout. The health probe uses
the public JSON route `/api/lti/security/jwks` because `/health_check` requires
compiled CSS and JavaScript.

On a Mac whose Docker daemon reports `http.docker.internal:3128` as its proxy,
container network requests may require that proxy explicitly. A tested build
invocation for this machine is:

```bash
docker compose build --build-arg HTTP_PROXY=http://http.docker.internal:3128 --build-arg HTTPS_PROXY=http://http.docker.internal:3128 runner
docker compose --profile setup build --build-arg HTTP_PROXY=http://http.docker.internal:3128 --build-arg HTTPS_PROXY=http://http.docker.internal:3128 canvas-init
```

If RubyGems also times out during first setup, use this invocation in place of
the normal `canvas-init` run. It sets the proxy only for this container.

```bash
docker compose --profile setup run --rm \
  -e https_proxy=http://http.docker.internal:3128 \
  -e http_proxy=http://http.docker.internal:3128 \
  -e no_proxy=localhost,127.0.0.1,postgres,redis,canvas canvas-init
```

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

Run the Rails integration specs only in an isolated test project. Canvas's
spec helper resets its test database and uses a separate Redis database.

```bash
docker compose --profile canvas run --rm --no-deps -e RAILS_ENV=test canvas \
  bundle exec rake db:migrate
docker compose --profile canvas run --rm --no-deps -e RAILS_ENV=test canvas \
  bundle exec rspec /teachagent/canvas_docker/spec/snapshot_spec.rb
```

Old TeachAgentBench revisions and branches still pin the former fork commit.
Deleting that remote does not rewrite their history; use a revision containing
this migration for fresh clones. This migration does not complete missing real
Canvas scoring, per-task reset, or full exam fidelity described above.
