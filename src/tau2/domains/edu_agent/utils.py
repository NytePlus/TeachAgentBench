"""Paths and runtime settings for TeachAgentBench's education domains."""

import os
from pathlib import Path

from tau2.domains.edu_agent.dataset import dataset_root
from tau2.utils.utils import DATA_DIR

EDU_AGENT_DATA_DIR = dataset_root()
EDU_AGENT_DB_PATH = EDU_AGENT_DATA_DIR / "fixtures" / "mock_lms" / "environment_db.json"
EDU_AGENT_POLICY_PATH = EDU_AGENT_DATA_DIR / "policies" / "teacher.md"
EDU_AGENT_S0_POLICY_PATH = EDU_AGENT_DATA_DIR / "policies" / "situated_tutoring.md"
EDU_AGENT_TASK_SET_PATH = (
    EDU_AGENT_DATA_DIR / "tasks" / "stage2_teaching_workflows.json"
)

CANVAS_MODE = os.getenv("EDU_CANVAS_MODE", "mock")
CANVAS_URL = os.getenv("EDU_CANVAS_URL", "http://localhost:10001")
CANVAS_TOKEN = os.getenv("EDU_CANVAS_TOKEN", "")
CANVAS_HTTP_TIMEOUT = float(os.getenv("EDU_CANVAS_HTTP_TIMEOUT", "30"))
CANVAS_ID_MAP_PATH = Path(
    os.getenv(
        "TEACHAGENT_CANVAS_ID_MAP_PATH",
        str(DATA_DIR / "simulations" / "canvas_id_map.json"),
    )
)

SLIDES_WORKSPACE = os.getenv("EDU_SLIDES_WORKSPACE", "/tmp/edu_agent_slides")
DOCS_WORKSPACE = os.getenv("EDU_DOCS_WORKSPACE", "/tmp/edu_agent_docs")
EXCEL_WORKSPACE = os.getenv("EDU_EXCEL_WORKSPACE", "/tmp/edu_agent_excel")
CODE_WORKSPACE = os.getenv("EDU_CODE_WORKSPACE", "/tmp/edu_agent_code")
ARTIFACTS_DIR = DATA_DIR / "simulations" / "artifacts"

SEARCH_MODE = os.getenv("EDU_SEARCH_MODE", "snapshot")
SEARCH_URL = os.getenv("EDU_SEARCH_URL", "http://localhost:10002")
STRICT_SNAPSHOT = os.getenv("EDU_SEARCH_STRICT_SNAPSHOT", "1").lower() not in {
    "0",
    "false",
    "no",
    "off",
}
ENABLE_SOURCE_PACK = os.getenv("EDU_SEARCH_ENABLE_SOURCE_PACK", "1").lower() not in {
    "0",
    "false",
    "no",
    "off",
}
SNAPSHOT_DIR = Path(
    os.getenv(
        "EDU_SEARCH_SNAPSHOT_DIR",
        str(EDU_AGENT_DATA_DIR / "fixtures" / "search_snapshots"),
    )
)
SOURCE_PACK_PATH = Path(
    os.getenv(
        "EDU_SEARCH_SOURCE_PACK_PATH",
        str(
            EDU_AGENT_DATA_DIR
            / "fixtures"
            / "search_source_packs"
            / "s2_search_heavy_source_pack.json"
        ),
    )
)
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")
