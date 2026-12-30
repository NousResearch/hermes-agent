"""Per-turn file-mutation bookkeeping: which files this turn's write_file / patch calls changed."""

from __future__ import annotations

import json

from agent.tool_dispatch_helpers import _extract_file_mutation_targets
from run_agent import AIAgent


class TestExtractFileMutationTargets:
    def test_non_mutating_tool_returns_empty(self):
        assert _extract_file_mutation_targets("read_file", {"path": "/x"}) == []
        assert _extract_file_mutation_targets("terminal", {"command": "ls"}) == []

    def test_patch_replace_mode_returns_path(self):
        args = {"mode": "replace", "path": "/tmp/a.md", "old_string": "x", "new_string": "y"}
        assert _extract_file_mutation_targets("patch", args) == ["/tmp/a.md"]

    def test_patch_v4a_multi_file(self):
        body = (
            "*** Begin Patch\n"
            "*** Update File: /tmp/a.md\n"
            "@@ @@\n-a\n+b\n"
            "*** Add File: /tmp/new.md\n"
            "+fresh\n"
            "*** Delete File: /tmp/old.md\n"
            "*** End Patch\n"
        )
        args = {"mode": "patch", "patch": body}
        paths = _extract_file_mutation_targets("patch", args)
        assert paths == ["/tmp/a.md", "/tmp/new.md", "/tmp/old.md"]

    def test_patch_v4a_accepts_no_space_after_asterisks(self):
        """Match patch_parser / file_tools: ``***Update File:`` (no space)."""
        body = "***Update File: nospace.py\n"
        assert _extract_file_mutation_targets(
            "patch", {"mode": "patch", "patch": body}
        ) == ["nospace.py"]


def _bare_agent() -> AIAgent:
    agent = object.__new__(AIAgent)
    agent._turn_file_mutation_paths = set()
    return agent


class TestRecordFileMutationResult:
    def test_failed_edit_records_nothing(self):
        agent = _bare_agent()
        agent._record_file_mutation_result(
            "patch", {"mode": "replace", "path": "/repo/a.md", "old_string": "x", "new_string": "y"},
            json.dumps({"success": False, "error": "Could not find old_string"}), is_error=True,
        )
        assert agent._turn_file_mutation_paths == set()
        assert not hasattr(agent, "_turn_failed_file_mutations")

    def test_landed_edit_records_resolved_path(self):
        agent = _bare_agent()
        result = json.dumps({"bytes_written": 3, "lint": {"status": "error", "output": "SyntaxError"},
                             "resolved_path": "/repo/src/app.py"})
        agent._record_file_mutation_result("write_file", {"path": "src/app.py", "content": "x"}, result, is_error=True)
        assert agent._turn_file_mutation_paths == {"/repo/src/app.py"}
