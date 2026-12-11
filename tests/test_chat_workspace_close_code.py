"""The dashboard chat must not strand a tab on a workspace that no longer exists.

``/api/pty?cwd=`` carries the workspace the picker last stored in localStorage.
``resolve_chat_cwd`` rightly fails closed on a dead path, but the old code
reported it as a generic start failure (close 1011): the SPA rendered "click
Start new session", the click replayed the same stored value, and the tab failed
identically forever with no affordance anywhere in the UI to forget it.

Close 4411 tells the client the failure is healing-able: drop the stored pick and
redial once in the default directory.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from hermes_cli.web_routers.chat_workspaces import resolve_chat_cwd
from hermes_cli.web_routers.chat_ws_errors import chat_workspace_failure_message
from hermes_cli.web_server_chat import PTY_CLOSE_BAD_WORKSPACE, _pty_fail_workspace


class _FakeWebSocket:
    """Only the two calls ``_pty_fail_workspace`` makes, plus the inputs it logs."""

    def __init__(self, client_host: str = "100.123.28.74") -> None:
        self.sent: list[str] = []
        self.closed: tuple[int, str] | None = None
        self.client = type("C", (), {"host": client_host})()

    async def send_text(self, text: str) -> None:
        self.sent.append(text)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = (code, reason)


def test_close_code_is_distinct_from_every_used_code():
    # Already spoken for: 4401/4403/4404/4408 rejections, 4409 superseded,
    # 4410 process exit, 1011 start failure, 1013 try-again-later.
    assert PTY_CLOSE_BAD_WORKSPACE == 4411
    assert PTY_CLOSE_BAD_WORKSPACE not in {4401, 4403, 4404, 4408, 4409, 4410, 1011, 1013}


def test_resolve_chat_cwd_refuses_a_dead_directory(tmp_path):
    missing = tmp_path / "deleted-workspace"
    with pytest.raises(HTTPException) as excinfo:
        resolve_chat_cwd(str(missing))
    assert excinfo.value.status_code == 400
    assert "does not exist" in str(excinfo.value.detail)


def test_resolve_chat_cwd_keeps_none_for_an_unset_workspace():
    assert resolve_chat_cwd(None) is None
    assert resolve_chat_cwd("   ") is None


def test_failure_message_names_the_offending_path():
    text = chat_workspace_failure_message("/vol1/gone")
    assert "`/vol1/gone`" in text
    assert "does not exist" in text
    # A missing/blank path must still read as a sentence.
    assert "selected folder" in chat_workspace_failure_message("")


@pytest.mark.asyncio
async def test_pty_fail_workspace_closes_4411_and_names_the_path():
    ws = _FakeWebSocket()
    exc = HTTPException(status_code=400, detail="Working directory does not exist: D:\\proj")
    await _pty_fail_workspace(ws, exc, "D:\\proj")

    assert ws.closed is not None, "the socket must be closed, not left hanging"
    code, reason = ws.closed
    assert code == PTY_CLOSE_BAD_WORKSPACE
    # The reason is what lands in the browser console for a support report.
    assert "D:\\proj" in reason
    # And the terminal line tells the user what will happen next.
    body = "".join(ws.sent)
    assert "D:\\proj" in body
    assert "default directory" in body


@pytest.mark.asyncio
async def test_pty_fail_workspace_survives_a_non_http_exception():
    """A raising probe must not turn a workspace refusal into a 500."""
    ws = _FakeWebSocket()
    await _pty_fail_workspace(ws, RuntimeError("boom"), "")
    assert ws.closed is not None
    assert ws.closed[0] == PTY_CLOSE_BAD_WORKSPACE
