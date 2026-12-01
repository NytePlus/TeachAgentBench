"""
EduAgent Domain — Environment Builder

Assembles the full tool suite based on EDU_CANVAS_MODE:
  "mock"   → CanvasTools (mock DB) + analytics + content tools
  "docker" → CanvasHTTPTools (Canvas Docker) + all tools
  "real"   → CanvasHTTPTools (real Canvas) + all tools
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from tau2.data_model.tasks import Task
from tau2.domains.edu_agent.data_model import EduAgentDB
from tau2.domains.edu_agent.dataset import dataset_root, load_tasks
from tau2.domains.edu_agent.tools.analytics_tools import AnalyticsTools
from tau2.domains.edu_agent.tools.code_tools import CodeTools
from tau2.domains.edu_agent.tools.docx_tools import DocxTools
from tau2.domains.edu_agent.tools.excel_tools import ExcelTools
from tau2.domains.edu_agent.tools.google_slides_tools import GoogleSlidesTools
from tau2.domains.edu_agent.tools.search_tools import SearchTools
from tau2.domains.edu_agent.tools.slides_tools import SlidesTools
from tau2.domains.edu_agent.tools.utility_tools import UtilityTools
from tau2.domains.edu_agent.utils import (
    ARTIFACTS_DIR,
    CANVAS_MODE,
    CANVAS_TOKEN,
    CANVAS_URL,
    CODE_WORKSPACE,
    DOCS_WORKSPACE,
    EXCEL_WORKSPACE,
    SLIDES_WORKSPACE,
)
from tau2.environment.environment import Environment
from tau2.environment.toolkit import GenericToolKit, ToolKitBase


class CombinedToolKit(ToolKitBase):
    """
    Combines multiple ToolKitBase sub-toolkits into a single flat tool namespace.

    Tools from each sub-kit are registered at the combined level, so the agent
    sees one unified tool list regardless of which kit they came from.
    """

    def __init__(self, *kits: ToolKitBase, db=None):
        super().__init__(db)
        self._kits = list(kits)
        names = [name for kit in self._kits for name in kit.tools]
        if len(names) != len(set(names)):
            duplicates = sorted({name for name in names if names.count(name) > 1})
            raise ValueError(f"Duplicate tool names: {duplicates}")

    def update_db(self, update_data=None):
        """Keep all stateful sub-toolkits bound to the initialized database."""
        previous = self.db
        super().update_db(update_data)
        for kit in self._kits:
            if kit.db is previous:
                kit.db = self.db

    @property
    def tools(self):
        """Merge bound-method tool dicts from all sub-kits into one namespace."""
        combined = {}
        for kit in self._kits:
            combined.update(kit.tools)
        return combined

    def __getattr__(self, name: str):
        for kit in self.__dict__.get("_kits", []):
            try:
                return getattr(kit, name)
            except AttributeError:
                continue
        raise AttributeError(f"No tool '{name}' found in any sub-kit.")


def get_environment(
    db: Optional[EduAgentDB] = None,
    solo_mode: bool = False,
    canvas_mode: Optional[str] = None,
) -> Environment:
    """
    Build the EduAgent environment with the appropriate tool suite.

    Args:
        db:           Optional pre-loaded EduAgentDB (loads from disk if None).
        solo_mode:    Unsupported; education tasks require a simulated user.
        canvas_mode:  Override EDU_CANVAS_MODE environment variable.
                      'mock' | 'docker' | 'real'
    """
    if solo_mode:
        raise ValueError("Solo mode not supported for edu_agent")
    mode = canvas_mode or CANVAS_MODE
    if mode not in {"mock", "docker", "real"}:
        raise ValueError(f"Unsupported Canvas mode: {mode}")
    if db is None:
        db = EduAgentDB.load(
            dataset_root() / "fixtures" / "mock_lms" / "environment_db.json"
        )

    # Always include these tool kits
    analytics = AnalyticsTools(db)
    search = SearchTools()
    slides = SlidesTools(workspace_dir=SLIDES_WORKSPACE)
    docs = DocxTools(workspace_dir=DOCS_WORKSPACE)
    excel = ExcelTools(workspace_dir=EXCEL_WORKSPACE)
    # Content-generation/evaluation helper tools (generate_quiz_questions / generate_student_feedback /
    # generate_content / evaluate_response) are intentionally NOT provided or registered: per standard agent-benchmark
    # convention (tau-bench/SWE-bench), the agent IS the LLM and generates/evaluates
    # content itself — tools are only for environment reads/actions/compute. The agent
    # designs questions/feedback itself, then calls create_quiz/send_message.
    code = CodeTools(workspace_dir=CODE_WORKSPACE)
    generic = GenericToolKit()
    google_slides = GoogleSlidesTools(db=db)
    utility = UtilityTools()

    if mode in ("docker", "real"):
        from tau2.domains.edu_agent.tools.canvas_http_tools import (
            CanvasHTTPClient,
            CanvasHTTPTools,
        )

        client = CanvasHTTPClient(base_url=CANVAS_URL, token=CANVAS_TOKEN)
        canvas_tools = CanvasHTTPTools(client=client, db=db)
    else:
        # mock mode — use existing CanvasTools
        from tau2.domains.canvas_tutoring.tools import CanvasTools

        canvas_tools = CanvasTools(db)

    tools = CombinedToolKit(
        canvas_tools,
        *([analytics] if mode == "mock" else []),
        search,
        slides,
        docs,
        excel,
        google_slides,
        code,
        generic,
        utility,
        db=db,
    )

    policy = (dataset_root() / "policies" / "teacher.md").read_text(encoding="utf-8")

    return Environment(
        domain_name="edu_agent",
        policy=policy,
        tools=tools,
        solo_mode=solo_mode,
    )


def save_run_artifacts(
    run_id: str,
    db: Optional[EduAgentDB] = None,
    extra_metadata: Optional[dict] = None,
) -> Path:
    """
    Save all intermediate artifacts from an agent run to a persistent directory.

    Copies .pptx / .docx / .xlsx files from the temp workspaces and optionally
    serialises the final DB write-state to JSON for post-run inspection.

    Args:
        run_id:         A unique label for this run (e.g. task_id or timestamp).
        db:             The EduAgentDB / CanvasDB in-memory state after the run.
                        If provided, its write-state is serialised.
        extra_metadata: Optional dict written to metadata.json alongside artifacts.

    Returns:
        Path to the artifact directory created for this run.
    """
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = ARTIFACTS_DIR / f"{run_id}_{ts}"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []

    # Copy office files from all temp workspaces
    for workspace_env, suffix in [
        (SLIDES_WORKSPACE, ".pptx"),
        (DOCS_WORKSPACE, ".docx"),
        (EXCEL_WORKSPACE, ".xlsx"),
        (CODE_WORKSPACE, ".pptx"),
        (CODE_WORKSPACE, ".docx"),
        (CODE_WORKSPACE, ".xlsx"),
    ]:
        workspace = Path(workspace_env)
        if workspace.exists():
            for src in workspace.glob(f"*{suffix}"):
                dst = artifact_dir / src.name
                shutil.copy2(src, dst)
                copied.append(src.name)

    # Serialise DB write-state
    if db is not None:
        try:
            db_state: dict = {}
            # Canvas write-state fields
            for field in (
                "messages",
                "advisor_flags",
                "created_quizzes",
                "course_quizzes",
                "announcements",
                "grade_submissions",
                "pages",
                "rubrics",
                "modules",
                "calendar_events",
            ):
                items = getattr(db, field, {})
                if items:
                    db_state[field] = {k: v.model_dump() for k, v in items.items()}

            # Google Slides presentations (mock state with slide content)
            presentations = getattr(db, "presentations", {})
            if presentations:
                db_state["presentations"] = {}
                for pid, prs in presentations.items():
                    db_state["presentations"][pid] = (
                        prs.model_dump() if hasattr(prs, "model_dump") else prs
                    )

            if db_state:
                db_path = artifact_dir / "db_write_state.json"
                db_path.write_text(json.dumps(db_state, indent=2, ensure_ascii=False))
                copied.append("db_write_state.json")
        except Exception as exc:
            print(f"[save_run_artifacts] WARN: could not serialise DB state: {exc}")

    # Write metadata
    metadata = {
        "run_id": run_id,
        "timestamp": ts,
        "files_saved": copied,
        **(extra_metadata or {}),
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"[save_run_artifacts] Saved {len(copied)} artifacts to {artifact_dir}")
    return artifact_dir


def get_tasks(task_split_name: Optional[str] = None) -> list[Task]:
    """Load teaching-workflow tasks from the Hugging Face dataset."""
    return load_tasks("stage2_teaching_workflows", task_split_name=task_split_name)


def get_tasks_split() -> dict[str, list[str]]:
    """Expose the benchmark's default evaluation split."""
    return {"base": [task.id for task in get_tasks()]}
