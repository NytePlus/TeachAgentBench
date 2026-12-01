"""Compatibility paths into the shared Hugging Face dataset."""

from tau2.domains.edu_agent.dataset import dataset_root

TUTORING_DATA_DIR = dataset_root()
TUTORING_DB_PATH = TUTORING_DATA_DIR / "fixtures" / "mock_lms" / "environment_db.json"
TUTORING_POLICY_PATH = TUTORING_DATA_DIR / "policies" / "situated_tutoring.md"
TUTORING_SKILLS_DIR = TUTORING_DATA_DIR / "skills"
TUTOR_TUTORING_SKILL_PATH = TUTORING_POLICY_PATH
TUTORING_TASK_SET_PATH = TUTORING_DATA_DIR / "tasks" / "stage0_situated_tutoring.json"
