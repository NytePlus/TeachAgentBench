"""TeachArena mock Canvas compatibility environment."""

from typing import Optional

from tau2.data_model.tasks import StructuredUserInstructions, Task
from tau2.domains.canvas_tutoring.data_model import CanvasDB
from tau2.domains.canvas_tutoring.tools import CanvasTools
from tau2.domains.edu_agent.data_model import EduAgentDB
from tau2.domains.edu_agent.dataset import dataset_root, load_tasks
from tau2.environment.environment import Environment


def get_environment(
    db: Optional[CanvasDB] = None, solo_mode: bool = False
) -> Environment:
    """Build the original Canvas-shaped mock tool suite."""
    if solo_mode:
        raise ValueError("Solo mode not supported for canvas_tutoring")
    if db is None:
        db = EduAgentDB.load(
            dataset_root() / "fixtures" / "mock_lms" / "environment_db.json"
        )
    policy = (dataset_root() / "policies" / "teacher.md").read_text(encoding="utf-8")
    return Environment(
        domain_name="canvas_tutoring", policy=policy, tools=CanvasTools(db)
    )


def get_tasks(task_split_name: Optional[str] = None) -> list[Task]:
    """Load teaching-workflow tasks from the dataset repository."""
    tasks = load_tasks("stage2_teaching_workflows", task_split_name=task_split_name)
    # Adapt the scenario domain to this registered compatibility task set.
    # Loaded objects are fresh; the published task files remain unchanged.
    for task in tasks:
        if isinstance(task.user_scenario.instructions, StructuredUserInstructions):
            task.user_scenario.instructions.domain = "canvas_tutoring"
    return tasks


def get_tasks_split() -> dict[str, list[str]]:
    """Expose the benchmark's default evaluation split."""
    return {"base": [task.id for task in get_tasks()]}
