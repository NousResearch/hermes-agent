"""A save-login prompt no client answered is reported as unavailable, never as the user's decline (#135420).

The real TUI gateway bridge (``_wire_callbacks``) asks the renderer with a ``vault.save_login`` server
request. A client that cannot show the card answers with an error (or never answers); that used to reach
``browser_vault_save_login`` as the same empty answer the card's decline sends, so the agent was told
"the user chose not to save ... do not ask again" for a prompt nobody saw.
"""

import json
import sys
import threading
from unittest.mock import patch

import pytest


@pytest.mark.parametrize(("response", "error_type"), [
    ({"error": {"code": -32601, "message": "method not found"}}, "prompt_unavailable"),  # no card on this client
    ({"result": {"value": ""}}, "save_declined"),  # the card answered: the user declined
])
def test_save_login_reports_an_unanswered_card_as_unavailable(monkeypatch, tmp_path, response, error_type):
    from hermes_cli import banner

    # The real server binds callbacks on import; isolate only its process-wide side effects.
    monkeypatch.setattr(banner, "prefetch_update_check", lambda: None)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    from tui_gateway import server, server_requests
    from agent.vault_backends import unlock
    from agent.vault_store import VaultStore
    from tools import browser_vault_tool, project_tools, skills_tool, terminal_tool

    monkeypatch.setattr(terminal_tool, "_callback_tls", threading.local())
    monkeypatch.setattr(unlock, "_callback_tls", threading.local())
    monkeypatch.setattr(unlock, "_current_session_tls", threading.local())
    monkeypatch.setattr(project_tools, "_workspace_callback", None)
    monkeypatch.setattr(skills_tool, "_secret_capture_callback", None)

    sid = "vault-save-unanswered"
    monkeypatch.setitem(server._sessions, sid, {"session_key": "vault-save-conversation", "source": "tui"})

    def answer(frame):
        if frame.get("method") == "vault.save_login":
            assert server_requests.resolve_response({"jsonrpc": "2.0", "id": frame["id"], **response})
        return True

    monkeypatch.setattr(server, "write_json", answer)
    store = VaultStore(base_dir=tmp_path / "vault")
    try:
        server._wire_callbacks(sid)
        with patch("agent.vault_store.get_vault_store", return_value=store), \
                patch.object(browser_vault_tool, "_focus_bound_origin", return_value=None), \
                patch.object(browser_vault_tool, "_current_page_origin", return_value="https://acme.test"):
            out = json.loads(browser_vault_tool.browser_vault_save_login(task_id="t"))
    finally:
        server_requests.reset_for_tests()

    assert (out["success"], out["error_type"]) == (False, error_type)
    assert store.list_items() == []
