# TeachAgentBench architecture

The main repository is a direct fork of tau2-bench. All upstream history and domains remain available, including newer upstream additions such as `intake`. The installed distribution and Python namespace remain `tau2`; only the product/repository identity changes. Educational dependencies are opt-in through the `education` extra.

## Repositories

| Component | Origin | Upstream | Local path |
| --- | --- | --- | --- |
| Framework | NytePlus/TeachAgentBench | sierra-research/tau2-bench | project root |
| Canvas | NytePlus/canvas-fork | instructure/canvas-lms | vendor/canvas-lms |
| Dataset | HF NytePlus/TeachAgentBench | source recorded in manifest | data/tau2/domains/edu_agent |

Git submodule entries pin commits. Remote settings other than those in `.gitmodules` are local checkout configuration; initialize upstream remotes after cloning. Main framework changes remain reviewable against upstream rather than renaming `tau2` imports.

## Dataset and domain mapping

| Stage | Tasks | Environment | User |
| --- | ---: | --- | --- |
| stage0_situated_tutoring | 100 | tutoring | teachagent_student |
| stage1_pedagogical_judgment | 117 | edu_agent | user_simulator |
| stage2_teaching_workflows | 137 | edu_agent | user_simulator |

`canvas_tutoring` remains a compatibility Mock domain. Every educational task set is registered natively in `tau2.registry`. Stage 0's student's structured learning profile is added to the simulator instructions; evaluation post-quiz answers are not injected into the student prompt. Qwen-Max is the default student model, configurable through the standard LiteLLM provider interface.

The loader reads the pinned local dataset by default. Set `TEACHAGENT_DATASET_PATH` to use an alternate snapshot. It validates manifest schema/version, task models, unique IDs, task counts and SHA-256 checksums. `base` and `test` select the full published evaluation set; unsupported split names fail. `scripts/download_dataset.py` requires a full HF commit SHA and an empty output directory so it cannot overwrite a submodule or silently follow a moving branch.

## Compatibility and attribution

TeachArena source: https://huggingface.co/datasets/CinderD/TeachArena/tree/d9a673dc7c32d45df6c08a05e70d276da9e8a164 . The initial 354 task files are byte-for-byte copies. Policies, rubrics and synthetic environment fixture retain their source content. New manifests, schemas and directory placement describe the repackaging.

Source modules are copied into `src/tau2/domains/`; scoring implementation is isolated inside `src/tau2/evaluator/teacharena/`. The existing evaluator entry point dispatches only the three education domains to the adapter. Upstream evaluators remain intact. Optional educational metadata is preserved by Task/RewardType additions without changing upstream task hashes when these fields are absent. Education language binding uses the native `teachagent` pack extension, preserves dataset personas, and currently supports English text only. The upstream runner builder and multilingual runtime source remain unchanged because their bytes are included in frozen intake benchmark pins.

Combined tools share one DB after initialization; separate environments load separate fixture instances. Office tools create actual DOCX/PPTX/XLSX artifacts. Code tools run subprocesses within the runner container and are not a security sandbox by themselves.

## Current limits

- The Qwen-Max student supports dialogue and persona conditioning, but the released student-state/post-quiz protocol is not yet ported. The CLI rejects Stage 0 tasks requiring STUDENT_OUTCOME before provider calls, and the evaluator refuses trajectories missing the required state/post-quiz evidence. These tasks can be validated and inspected; complete Stage 0 scoring is pending.

- This is a framework migration and initial data release, not a reproduced TeachArena score report. Paid teacher/student/judge evaluations require API credentials and were not automatically launched.
- Educational scoring supports text half-duplex only. Real Canvas scoring requires an immutable snapshot adapter; live write replay is deliberately rejected before scoring.
- The released optional HTTP toolkit retains some fixture fallbacks and incomplete file-upload semantics. Real LMS workflows do not yet have full parity with the Mock benchmark. See `docs/canvas.md` for seed/export scope.
- Search snapshots/source packs are absent from the original release. Search-dependent Stage 2 tasks require additional fixtures or a configured search service and must not be reported as validated solely because the task loads.
- Runtime artifact workspaces are shared within a runner; run at concurrency 1. Independent parallel runs require separate containers/workspaces.

## Updating upstream

Fetch and merge upstream changes into a review branch; do not overwrite education modules with the TeachArena installer. Run the integration and system suites, plus affected upstream tests. To update a submodule, commit/push changes in its own repository first, then stage the resulting gitlink in the framework. Dataset changes must update counts/checksums/version and preserve provenance.
