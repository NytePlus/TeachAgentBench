# TeachArena evaluator provenance

Adapted from [CinderD/TeachArena](https://huggingface.co/datasets/CinderD/TeachArena), commit `d9a673dc7c32d45df6c08a05e70d276da9e8a164` (2026-09-27), copyright 2026 TeachArena authors, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See LICENSE.

Changes in TeachAgentBench: isolated imports; current tau2 argument forwarding; dataset-relative rubric paths; explicit tutoring helper imports; strict premature-termination handling; explicit rejection of full-duplex scoring and live Canvas replay; goal-state scoring fixes. The educational scoring formulas are retained from this release. This package does not replace the upstream evaluators.
