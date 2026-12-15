"""Under a managed (hosted) scope this host's project files never reach a prompt, so the project
instructions preview reads none of them and a save writes nothing. Driven with the real scope binding."""

from __future__ import annotations

import pytest

from agent.prompt_builder import build_context_files_prompt
from agent.runtime_scope import bind_state
from hermes_cli import project_instructions as pi
from hermes_scope import Principal, Scope


def test_managed_scope_neither_reads_nor_overwrites_project_rules(tmp_path):
    (tmp_path / ".git").mkdir()
    rules = tmp_path / ".hermes.md"
    rules.write_text("Managed rule.\n", encoding="utf-8")
    revision = pi.revision_of(rules.read_bytes())
    assert pi.project_instructions([(str(tmp_path), True)])["folders"][0]["editable"]["content"] == "Managed rule.\n"

    with bind_state(Scope("acme", "agent-7", Principal("u1"), owner=Principal("u1"), can_administer=True)):
        assert build_context_files_prompt(cwd=str(tmp_path), skip_soul=True) == ""
        seen = pi.project_instructions([(str(tmp_path), True)])
        assert seen["read_only_reason"] == "hosted"
        assert seen["folders"][0]["sources"] == [] and seen["folders"][0]["editable"] is None
        with pytest.raises(PermissionError):
            pi.save_instructions(str(tmp_path), "Overwritten.", revision)

    assert rules.read_text(encoding="utf-8") == "Managed rule.\n"
