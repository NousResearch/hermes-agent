"""A delegation batch need not threat-scan the same project instructions twice."""

import pytest

from agent import prompt_builder
from agent.subagents import spawn
from hermes_cli import lifecycle
from hermes_constants import get_hermes_home
from run_agent import AIAgent


@pytest.mark.parametrize("outside_workspace", [False, pytest.param(True, marks=pytest.mark.platforms("posix"))])
def test_siblings_reuse_clean_scan_but_load_current_project_context(tmp_path, monkeypatch, outside_workspace):
    endpoint = "http://127.0.0.1:9/v1"
    (get_hermes_home() / "config.yaml").write_text(
        "model:\n  default: fixture-model\n  provider: custom\n"
        f"  base_url: {endpoint}\n  context_length: 131072\n  ollama_num_ctx: 131072\n", encoding="utf-8",
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    context_file = workspace / "AGENTS.md"
    clean = "Use the project test runner."
    changed = "Use the project test runner.\u200b"
    context_file.write_text(clean, encoding="utf-8")
    outside_file = tmp_path / "outside.md"
    outside_file.write_text(clean, encoding="utf-8")
    scanned = []
    scan = prompt_builder._scan_for_threats

    def record_scan(content, scope):
        if content in (clean, changed):
            scanned.append(content)
        return scan(content, scope)

    hooks = []
    invoke_hook = lifecycle.invoke_hook

    def update_project_context(name, **kwargs):
        if name == "subagent_start":
            hooks.append(kwargs["child_goal"])
            if kwargs["child_goal"] == goals[1]:
                if outside_workspace:
                    context_file.unlink()
                    context_file.symlink_to(outside_file)
                else:
                    context_file.write_text(changed, encoding="utf-8")
        return invoke_hook(name, **kwargs)

    prompts = []

    def capture_before_dispatch(batch, background):
        for _, task, child in batch.children:
            prompts.append((task["goal"], child.ephemeral_system_prompt))
            spawn._detach_child(batch.parent_agent, child)
            child.close()
        return "{}"

    monkeypatch.setattr(prompt_builder, "_scan_for_threats", record_scan)
    monkeypatch.setattr(lifecycle, "invoke_hook", update_project_context)
    monkeypatch.setattr(spawn, "_run_batch", capture_before_dispatch)
    parent = AIAgent(
        model="fixture-model", provider="custom", api_mode="chat_completions",
        base_url=endpoint, api_key="fixture-placeholder", cwd=str(workspace),
        quiet_mode=True, platform="cli", enabled_toolsets=["file"], skip_context_files=True, skip_memory=True,
    )
    goals = [f"Return acknowledgement for task {i}." for i in range(5)]
    try:
        result = spawn.delegate_task(tasks=[{"goal": goal} for goal in goals[:3]], parent_agent=parent)
        assert result == "{}", result
        context_file.unlink()
        context_file.write_text(clean, encoding="utf-8")
        result = spawn.delegate_task(tasks=[{"goal": goal} for goal in goals[3:]], parent_agent=parent)
        assert result == "{}", result
    finally:
        parent.close()

    assert hooks == goals
    assert [goal for goal, _ in prompts] == hooks
    _, first = prompts[0]
    assert clean in first
    assert prompts[1][1] == first == prompts[3][1] == prompts[4][1]
    assert clean not in prompts[2][1]
    if outside_workspace:
        assert "## AGENTS.md" not in prompts[2][1]
        assert scanned == [clean, clean]
    else:
        assert "[BLOCKED: AGENTS.md" in prompts[2][1]
        assert scanned == [clean, changed, clean]
