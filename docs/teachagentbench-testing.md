# TeachAgentBench validation

The benchmark's user interface is a command-line workflow. System tests invoke the real CLI; they do not substitute an API for a clickable web action. Pytest is retained from upstream. No model credentials or paid calls are required for the offline suite.

```bash
docker compose run --rm runner pytest tests/test_integration tests/test_system -q --junitxml=data/simulations/teachagent-tests.xml
docker compose run --rm runner python scripts/run_benchmark.py --validate-only
```

## Condition coverage matrix

| Condition ID | User goal | Condition | Positive coverage | Negative coverage | User action | API support | Acceptance signal | Gap/risk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-DATA-001 | Load the pinned dataset | Required dataset files exist | ST-001 | ST-002 | Run validate-only CLI | None | 354 tasks validated; absent files produce a recovery command | HF networking tested separately |
| C-DATA-002 | Use the requested stage | Stage and limit valid | ST-001 | ST-003 | Run CLI with stage/limit | None | Invalid selection exits nonzero before models | None |
| C-DATA-003 | Trust published task content | Checksum matches | ST-001 | IT-DATA-INTEGRITY | Run loader/CLI validation | Fixture setup only | Altered task file rejected | Integrity is not content-quality proof |
| C-DATA-004 | Avoid accidental split leakage | Split is declared | ST-001 | IT-SPLIT | Select base/test/train | None | Unsupported train split rejected | No training split published |
| C-RUN-001 | Start a native tau2 educational run | Domain/stage bound | IT-RUNNER | IT-MODE | Construct and run text benchmark | Stub model transport only | All stages construct; scripted dialogue saves results | Paid models not exercised |
| C-SCORE-001 | Preserve scoring semantics | Run completes normally | IT-SCORE | IT-STOP | Grade trajectory | Synthetic trajectory setup | Premature termination receives zero | LLM judge quality not measured |
| C-SCORE-002 | Avoid modifying Canvas during grading | Backend is Mock | IT-SCORE | IT-HTTP | Request score | Fail-before-construction assertion | Live replay refused with actionable message | Live snapshot scoring incomplete |
| C-SCORE-003 | Avoid incomplete Stage 0 scores | Student-state/post-quiz evidence exists | GAP-STUDENT-PROTOCOL | ST-004 | Run Stage 0 CLI | None | Missing protocol fails before model calls | Full student protocol pending |
| C-STATE-001 | Keep independent benchmark state | New run vs updated state | IT-STATE | IT-STATE | Initialize environment | Fixture setup only | Initialized tools share DB; fresh run unaffected | Parallel shared artifact folders unsupported |
| C-CANVAS-001 | Seed and inspect real Canvas | Canvas service ready | GAP-LIVE | GAP-LIVE | Compose init, seed, export | Real Canvas only | Expected native records and export IDs | Full Canvas service/seed smoke pending build availability |

## Test cases and evidence

- **ST-001** (`tests/test_system/test_teachagent_cli.py::test_st001_validate_published_dataset_without_api_keys`): researcher validates the bundled dataset; expects all three counts and native domains. Evidence: CLI output and JUnit.
- **ST-002** (`test_st002_missing_dataset_reports_recovery`): researcher selects a missing snapshot; expects failure and the submodule initialization command. Temporary directory is setup only.
- **ST-003** (`test_st003_invalid_selection_fails_before_models`): researcher supplies invalid stage/zero task count; expects argparse errors, with no provider calls.
- **IT-DATA-INTEGRITY / IT-SPLIT / IT-STATE / IT-RUNNER**: integration tests in `tests/test_integration/test_education_dataset.py` cover modified data, undeclared splits, state isolation and native orchestrator construction.
- **IT-SCORE / IT-STOP / IT-HTTP / IT-MODE**: `tests/test_integration/test_teacharena_evaluator.py` checks additive task metadata, upstream task fingerprint stability, deterministic response/goal-state scores, premature stops, mode restrictions, and transport-stubbed end-to-end text runs. Model responses are explicitly simulated for protocol validation; this is not a benchmark accuracy result.

- **ST-004** (`test_st004_incomplete_student_outcome_protocol_rejected_before_models`): researcher requests an outcome-scored Stage 0 task; the current dialogue simulator lacks the required protocol, so the CLI must fail before model calls. Complete Stage 0 scoring is a documented product gap.

The machine-readable manifest is `tests/test_system/coverage.json`. Preserve failing evidence and fix product behavior; do not mark missing live integration coverage as a successful end-to-end test. See `docs/validation-results.md` for this migration's actual run results and limitations.
