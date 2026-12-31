"""The gateway runs every turn of a session under ``task_id=session_id``. The end-of-turn cleanup used to
drop what that task had seen, so the next turn's ``write_file`` refused the agent's own file."""

import json
from types import SimpleNamespace

from agent.chat_completion_helpers import cleanup_task_resources
from tools.builtin.files import tool as file_tool
from tools.registry import registry


def test_next_turn_may_rewrite_its_own_file_but_not_one_changed_since(tmp_path):
    path, session = tmp_path / "chart.py", "20261017_000000_turns"

    def write(content):
        return json.loads(registry.dispatch("write_file", {"path": str(path), "content": content}, task_id=session))

    def end_turn():
        cleanup_task_resources(SimpleNamespace(verbose_logging=False, session_id=session), session)

    try:
        assert "error" not in write("first\n")
        end_turn()
        assert "error" not in write("second\n")
        end_turn()
        path.write_text("edited by someone else\n", encoding="utf-8")
        assert "modified since you last read it" in write("third\n")["error"]
        assert path.read_text(encoding="utf-8") == "edited by someone else\n"
    finally:
        file_tool.clear_file_ops_cache(session)
