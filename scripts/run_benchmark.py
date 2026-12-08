#!/usr/bin/env python3
"""Validate or run the Stage 2 TeachAgentBench tasks through the tau2 runner."""

import argparse
import json
from pathlib import Path

from tau2.domains.edu_agent.dataset import (
    STAGES,
    dataset_root,
    load_tasks,
    validate_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("2",), default="2")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--num-tasks", type=int, default=1)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--agent-llm", default="gpt-4.1")
    parser.add_argument("--user-llm", default="dashscope/qwen-max")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/simulations/teachagentbench")
    )
    args = parser.parse_args()
    if args.num_tasks < 1:
        parser.error("--num-tasks must be positive")
    counts = validate_dataset()
    from tau2.registry import registry

    stages = STAGES
    if args.task_id:
        known_ids = {task.id for stage in stages for task in load_tasks(stage)}
        unknown_ids = set(args.task_id) - known_ids
        if unknown_ids:
            parser.error(f"Unknown task IDs in selected stages: {sorted(unknown_ids)}")
    for stage in stages:
        registry.get_env_constructor("edu_agent")().get_tools()
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "valid",
                    "dataset": str(dataset_root()),
                    "counts": counts,
                    "total": sum(counts.values()),
                    "domains": registry.get_domains(),
                },
                ensure_ascii=False,
            )
        )
        return

    from tau2.data_model.simulation import TextRunConfig
    from tau2.domains.edu_agent.utils import CANVAS_MODE
    from tau2.runner.batch import run_tasks

    if CANVAS_MODE != "mock":
        parser.error(
            "Scored runs currently require EDU_CANVAS_MODE=mock; live Canvas replay needs an immutable snapshot adapter"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stage in stages:
        tasks = load_tasks(stage)
        if args.task_id:
            unknown = set(args.task_id) - {task.id for task in tasks}
            if unknown:
                parser.error(f"Unknown task IDs: {sorted(unknown)}")
            tasks = [task for task in tasks if task.id in args.task_id]
        tasks = tasks[: args.num_tasks]
        if not tasks:
            continue
        config = TextRunConfig(
            domain="edu_agent",
            task_set_name=stage,
            agent="llm_agent",
            user="user_simulator",
            llm_agent=args.agent_llm,
            llm_user=args.user_llm,
            num_trials=1,
            max_concurrency=1,
            max_steps=args.max_steps,
        )
        run_tasks(config, tasks, save_path=args.output_dir / f"{stage}.json")


if __name__ == "__main__":
    main()
