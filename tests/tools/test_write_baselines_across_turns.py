"""The gateway runs every turn of a session under ``task_id=session_id``. The end-of-turn cleanup used to
drop what that task had seen, so the next turn's ``write_file`` refused the agent's own file."""

import json
from types import SimpleNamespace

import pytest

from agent.chat_completion_helpers import cleanup_task_resources
from agent.tool_guardrails import _reset_read_dedup_caches
from tools.builtin.files import tool as file_tool
from tools.registry import registry

SESSION = "20261017_000000_turns"


@pytest.fixture
def chat(tmp_path):
    path = tmp_path / "chart.py"

    def call(tool, **args):
        return json.loads(registry.dispatch(tool, {"path": str(path), **args}, task_id=SESSION))

    def end_turn():
        cleanup_task_resources(SimpleNamespace(verbose_logging=False, session_id=SESSION), SESSION)
    yield SimpleNamespace(path=path, call=call, end_turn=end_turn)
    file_tool.clear_file_ops_cache(SESSION)


def test_next_turn_may_rewrite_its_own_file_but_not_one_changed_since(chat):
    assert "error" not in chat.call("write_file", content="first\n")
    chat.end_turn()
    assert "error" not in chat.call("patch", mode="replace", old_string="first", new_string="patched")
    assert "error" not in chat.call("write_file", content="second\n")
    chat.end_turn()
    chat.path.write_text("edited by someone else\n", encoding="utf-8")
    assert "modified since you last read it" in chat.call("write_file", content="third\n")["error"]
    assert chat.path.read_text(encoding="utf-8") == "edited by someone else\n"


@pytest.mark.parametrize("when", ["between turns", "after a patch", "during the turn that wrote it"])
def test_a_file_the_chat_can_no_longer_see_needs_a_fresh_read(chat, when):
    """Compaction, undo and retry all reset the read caches: the text may be gone from the conversation."""
    chat.call("write_file", content="first\nlast\n")
    if when != "during the turn that wrote it":
        chat.end_turn()
    if when == "after a patch":
        chat.call("read_file", offset=1, limit=1)
        chat.call("patch", mode="replace", old_string="first", new_string="patched")
    _reset_read_dedup_caches(SESSION, session_id=SESSION)
    if when == "during the turn that wrote it":
        chat.call("read_file", offset=1, limit=1)
        chat.end_turn()
    assert "error" in chat.call("write_file", content="from memory\n")
    chat.call("read_file")
    assert "error" not in chat.call("write_file", content="seen again\n")
