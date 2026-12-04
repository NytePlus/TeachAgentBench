"""Dataset integrity, domain state isolation, and model-free runner construction."""

import json
import shutil

import pytest

from tau2.data_model.simulation import TextRunConfig
from tau2.domains.edu_agent.dataset import STAGES, dataset_root, load_tasks
from tau2.domains.edu_agent.environment import get_environment
from tau2.runner.build import build_text_orchestrator


def test_modified_task_file_is_rejected(tmp_path):
    shutil.copytree(
        dataset_root(),
        tmp_path,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".git"),
    )
    path = tmp_path / "tasks" / f"{STAGES[0]}.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_tasks(STAGES[0], root=tmp_path)


def test_unknown_split_does_not_silently_use_all_tasks():
    with pytest.raises(ValueError, match="Unknown task split"):
        load_tasks(task_split_name="train")


@pytest.mark.parametrize("stage", STAGES)
def test_all_stages_build_native_orchestrator_without_provider_calls(stage):
    config = TextRunConfig(
        domain="tutoring" if stage == STAGES[0] else "edu_agent",
        task_set_name=stage,
        user="teachagent_student" if stage == STAGES[0] else "user_simulator",
        llm_user="dashscope/qwen-max",
        max_concurrency=1,
    )
    task = load_tasks(stage)[0]
    orchestrator = build_text_orchestrator(config, task)
    assert orchestrator is not None
    if stage == STAGES[0]:
        assert "Student model:" in orchestrator.user.instructions
        assert orchestrator.user.llm == "dashscope/qwen-max"


def test_combined_tools_share_updated_state_and_fresh_runs_are_isolated():
    environment = get_environment()
    before = environment.tools.db
    fresh = get_environment()
    state = json.loads(before.model_dump_json())
    student_id = next(iter(state["students"]))
    state["students"][student_id]["name"] = "Updated learner"
    updated = type(before).model_validate(state)
    environment.tools.update_db(updated)
    assert environment.tools.db.students[student_id].name == "Updated learner"
    assert fresh.tools.db.students[student_id].name != "Updated learner"


def test_existing_entity_benchmark_source_pins_remain_valid():
    from tau2.runner.presets import binding_revision, load_cell_language, load_frame

    for cell in load_frame("entity").cells:
        loaded = load_cell_language(cell.language, cell.domain, "voice")
        assert binding_revision(loaded) == cell.binding_revision
