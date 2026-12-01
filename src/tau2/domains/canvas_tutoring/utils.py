"""Compatibility paths into the shared Hugging Face dataset."""

from tau2.domains.edu_agent.dataset import dataset_root

CANVAS_TUTORING_DATA_DIR = dataset_root()
CANVAS_DB_PATH = (
    CANVAS_TUTORING_DATA_DIR / "fixtures" / "mock_lms" / "environment_db.json"
)
CANVAS_POLICY_PATH = CANVAS_TUTORING_DATA_DIR / "policies" / "teacher.md"
CANVAS_TASK_SET_PATH = (
    CANVAS_TUTORING_DATA_DIR / "tasks" / "stage2_teaching_workflows.json"
)
