"""Tool-free teaching environments backed by the shared benchmark dataset."""

from typing import Optional

from tau2.data_model.tasks import Task
from tau2.domains.edu_agent.data_model import EduAgentDB
from tau2.domains.edu_agent.dataset import dataset_root, load_tasks
from tau2.domains.tutoring.data_model import TutoringDB
from tau2.domains.tutoring.tools import TutoringTools
from tau2.environment.environment import Environment


def get_environment(
    db: Optional[TutoringDB] = None,
    solo_mode: bool = False,
    stage: str = "stage0_situated_tutoring",
) -> Environment:
    """Build a tool-free tutoring environment; Stage 1 uses the teacher policy."""
    if solo_mode:
        raise ValueError("Solo mode not supported for tutoring")
    if stage not in ("stage0_situated_tutoring", "stage1_pedagogical_judgment"):
        raise ValueError(f"Unsupported tutoring stage: {stage}")
    if db is None:
        db = EduAgentDB.load(
            dataset_root() / "fixtures" / "mock_lms" / "environment_db.json"
        )
    policy_name = (
        "situated_tutoring.md" if stage == "stage0_situated_tutoring" else "teacher.md"
    )
    policy = (dataset_root() / "policies" / policy_name).read_text(encoding="utf-8")
    return Environment(domain_name="tutoring", policy=policy, tools=TutoringTools(db))


def get_tasks(task_split_name: Optional[str] = None) -> list[Task]:
    """Load situated-tutoring tasks from the dataset repository."""
    return load_tasks("stage0_situated_tutoring", task_split_name=task_split_name)


def get_tasks_split() -> dict[str, list[str]]:
    """Expose the benchmark's default evaluation split."""
    return {"base": [task.id for task in get_tasks()]}
