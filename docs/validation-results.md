# Migration validation — 2026-12-01

## Pinned inputs

- Framework upstream: `sierra-research/tau2-bench` at `768f3d8fe8528b4f32a5096f9ed008ae50f48ead`.
- TeachArena source release: `CinderD/TeachArena` at `d9a673dc7c32d45df6c08a05e70d276da9e8a164`.
- Published dataset: `NytePlus/TeachAgentBench` at `004a1d42f58636e7ebe2ab2b1ec41a9eb1d9eb33`.
- Historical Canvas adapter validation used `5355cf4c7fd5301d2b1d21e0488568e6d2c20ef4`. The adapter has since moved to `vendor/canvas_docker/`, with Canvas pinned to official upstream `1c9f0bb8013ed69c4f2efe11fd483025469b7e6c`; this historical entry is not a claim that the migrated live stack has been validated.

Both GitHub repositories were verified as direct forks of the specified upstream repositories. Both submodule commits are published and pinned by the parent gitlinks. The Hugging Face checkout is clean. The standalone download script was also verified in Docker against the public pinned HF commit, without reusing the local dataset directory.

## Completed checks

Docker Compose runner build succeeded with the `education` and `dev` extras and the frozen lockfile. This Mac required the Docker daemon's existing proxy for outbound build downloads, as documented in `canvas.md`.

`docker compose run --rm -e UV_NO_SYNC=1 runner make check-all` passed: Ruff lint succeeded and 716 Python files were already formatted. Vendor code is excluded from the framework's Ruff scope and checked in its own repository.

```bash
docker compose run --rm runner pytest \
  tests/test_integration tests/test_system tests/test_environment.py \
  tests/test_tasks.py tests/test_user.py tests/test_domains/test_mock \
  tests/test_benchmark/test_banking_entity.py \
  -q --junitxml=data/simulations/teachagent-tests.xml
```

Result: **65 passed, 1 skipped**. The skip is inherited from upstream test conditions. Two upstream environment warnings remain (`audioop` deprecation and an unused pytest-asyncio config setting). The JUnit artifact is a local run output, not benchmark data.

`python scripts/run_benchmark.py --validate-only` succeeded inside Docker: stage counts **100 / 117 / 137**, total **354**, and education plus upstream domain registration present. `tau2 check-data` also passed. An additional compatibility comparison confirmed unchanged serialized payloads for 4,764 upstream tasks when educational metadata is absent. All frozen entity language bindings are covered by a regression test; the upstream runner builder and multilingual runtime files are byte-identical to upstream, with educational caller settings supplied through the native pack extension.

Native `run_domain()` was exercised with scripted transport responses and saved results; this validates runtime wiring, not model quality. State isolation and real DOCX creation/readback were also checked without external model calls.

Canvas checks completed: image build, Compose resolution, PostgreSQL/Redis health, container-visible submodule Git path, Ruby syntax for importer and specs, and seed planning (126 students, 12 courses, 432 enrollments, 38 assignments, 25 quizzes).

## Incomplete validation and product boundaries

- Full Canvas bootstrap, Rails specs, seed/export against a running LMS, and browser workflows have not passed. Bootstrap encountered dependency download/cache issues after its Git submodule path was corrected. Do not describe the stack as deployed or the importer as end-to-end verified.
- The Qwen-Max dialogue student does not yet implement the released student-state/post-quiz protocol. Outcome-scored Stage 0 tasks fail before model calls, and scoring refuses missing evidence instead of silently renormalizing partial scores.
- Live Canvas scoring/reset equivalence is not implemented. The adapter rejects live write replay. HTTP tools retain documented release limitations.
- No paid teacher/student/judge benchmark run was launched. Original TeachArena scores were not reproduced.
