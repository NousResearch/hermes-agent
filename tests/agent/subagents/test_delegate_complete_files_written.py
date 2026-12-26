"""``subagent.complete`` must carry the child's real ``files_written``."""
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from agent.subagents.child_run import _ChildRun
from tools.builtin.files import state as file_state


def test_emit_complete_files_written_nonempty(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_DISABLE_FILE_STATE_GUARD", raising=False)
    target = tmp_path / "out.txt"
    target.write_text("v\n", encoding="utf-8")
    captured: dict = {}
    # _ChildRun is a dataclass: child, parent_agent, task_index, goal, subagent_id, child_progress_cb.
    run = _ChildRun(
        MagicMock(session_id="s", session_estimated_cost_usd=None),
        SimpleNamespace(_current_task_id=None),
        0,
        goal="write the file",
        subagent_id=None,
        child_progress_cb=None,
    )
    run.child_task_id = "subagent-0-testchild"
    run.wall_start = time.time() - 1
    run.child_progress_cb = lambda topic, **kw: captured.update(kw, topic=topic)
    file_state.note_write(run.child_task_id, target)

    entry = {"status": "completed", "summary": "done", "api_calls": 1, "error": "", "duration_seconds": 1.0}
    run.emit_complete(result={}, entry=entry, duration=1.0)

    assert captured["topic"] == "subagent.complete"
    assert captured["files_written"] == [str(target)]
