"""Retired slash names over the TUI gateway RPCs: the old spelling answers its rename, runs nothing."""
import threading
import types

from hermes_cli.commands import retired_command_notice
from tui_gateway import server


def _session():
    return {"agent": types.SimpleNamespace(), "session_key": "session-key", "history": [],
            "history_lock": threading.Lock(), "history_version": 0, "running": False, "attached_images": [],
            "image_counter": 0, "cols": 80, "slash_worker": None, "show_reasoning": False,
            "tool_progress_mode": "all"}


def test_retired_snapshot_restore_answers_its_rename_and_runs_nothing():
    """``/snapshot`` is retired for ``/backup snapshot``: the old spelling only answers the notice."""
    server._sessions["sid"] = _session()
    try:
        worker_resp = server.handle_request({"id": "1", "method": "slash.exec",
                                             "params": {"command": "snapshot restore latest", "session_id": "sid"}})
        dispatch_resp = server.handle_request({"id": "2", "method": "command.dispatch",
                                               "params": {"arg": "restore latest", "name": "snapshot", "session_id": "sid"}})
    finally:
        server._sessions.pop("sid", None)
    assert worker_resp["result"]["output"] == retired_command_notice("snapshot")
    assert dispatch_resp["result"] == {"type": "exec", "output": retired_command_notice("snapshot")}
