"""Tool results carry names and text in the user's own language. Each must reach the model literally: as
``\\uXXXX`` escapes the same value costs several times the tokens and stays in history."""

import json
from unittest.mock import patch

import pytest

from agent.tool_dispatch_helpers import make_tool_result_message
from hermes_cli import projects_db as pdb
from tests.computer_use_fakes import reset_backend
from tools import project_tools
from tools.browser_dialog_tool import browser_dialog
from tools.cronjob_tools import cronjob
from tools.discord_tool import discord_admin_handler

_TEXT = "한글 이름 ✓"


def _assert_literal(result: str) -> None:
    assert _TEXT in result and "\\u" not in result.replace("\\\\", "")  # an escaped backslash may precede a "u"
    assert _TEXT in json.dumps(json.loads(result), ensure_ascii=False)


def test_cronjob_results_keep_text_literal():
    _assert_literal(cronjob(action="create", schedule="every 1h", name=_TEXT, prompt=_TEXT))
    _assert_literal(cronjob(action="list"))


def test_project_results_keep_text_literal(monkeypatch, tmp_path):
    connect = pdb.connect_closing
    monkeypatch.setattr(pdb, "connect_closing", lambda: connect(db_path=tmp_path / "projects.db"))
    _assert_literal(project_tools.project_create(_TEXT, path=str(tmp_path / "work")))
    _assert_literal(project_tools.project_list())


@pytest.mark.parametrize("action,args,reply", [
    ("list_guilds", {}, [{"id": "1", "name": _TEXT}]),
    ("server_info", {"guild_id": "1"}, {"id": "1", "name": _TEXT}),
    ("list_channels", {"guild_id": "1"}, [{"id": "2", "name": _TEXT, "type": 0, "position": 0}]),
    ("channel_info", {"channel_id": "2"}, {"id": "2", "name": _TEXT, "type": 0}),
    ("member_info", {"guild_id": "1", "user_id": "3"}, {"user": {"id": "3", "username": _TEXT}, "roles": []}),
])
def test_discord_results_keep_text_literal(monkeypatch, action, args, reply):
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
    with patch("tools.discord_tool._discord_request", return_value=reply):
        _assert_literal(discord_admin_handler(action=action, **args))


def test_computer_use_results_keep_text_literal(grant_computer_use_approvals):
    from tools.computer_use import tool as cu_tool
    from tools.computer_use.backend import CaptureResult, UIElement

    class Backend:
        def start(self): pass
        def stop(self): pass
        def is_available(self): return True
        def list_apps(self): return [{"name": _TEXT, "pid": 1}]

        def capture(self, mode="som", app=None):
            return CaptureResult(mode=mode, width=800, height=600, app=_TEXT, window_title=_TEXT,
                                 elements=[UIElement(index=1, role="AXButton", label=_TEXT)])

    reset_backend()
    try:
        with patch.object(cu_tool, "_new_backend", lambda mode: Backend()):
            _assert_literal(cu_tool.handle_computer_use({"action": "list_apps"}))
            _assert_literal(cu_tool.handle_computer_use({"action": "capture", "mode": "ax"}))
    finally:
        reset_backend()


def test_browser_dialog_result_keeps_text_literal():
    class Supervisor:
        def respond_to_dialog(self, **_):
            return {"ok": True, "dialog": {"message": _TEXT}}

    with patch("tools.browser_dialog_tool.SUPERVISOR_REGISTRY.get", return_value=Supervisor()):
        _assert_literal(browser_dialog(action="accept"))


@pytest.mark.parametrize("content", [
    json.dumps({"name": "ok \ud800"}, ensure_ascii=False),
    [{"type": "text", "text": "ok \ud800"}],
    {"_multimodal": True, "content": [{"type": "text", "text": "ok \ud800"}], "text_summary": "ok \ud800"},
])
def test_a_lone_surrogate_never_enters_history(content):
    """Literal text can carry half a surrogate pair from an outside source, which no UTF-8 request can encode."""
    message = make_tool_result_message("discord", content, "call-1")
    json.dumps(message["content"], ensure_ascii=False).encode("utf-8")


def test_memory_rejection_keeps_text_literal():
    from tools.memory_tool import MemoryStore, memory_tool

    _assert_literal(memory_tool(action="add", target=_TEXT, content="x", store=MemoryStore()))


def test_refused_tool_search_keeps_queries_literal():
    from tools.deferral import dispatch_tool_search
    from tools.managed_gateway_identity import CallRef

    for i in range(8):
        result = dispatch_tool_search({"queries": [f"{_TEXT}{i}"]}, current_tool_defs=[],
                                      call=CallRef(turn_id="non-ascii-turn"))
    assert json.loads(result)["results"][0]["refused"]
    _assert_literal(result)


def test_context_engine_error_keeps_text_literal():
    from types import SimpleNamespace

    from agent.tool_executor import _resolve_sequential_dispatch, _ToolCallRef

    agent = SimpleNamespace(
        _context_engine_tool_names={"probe"}, context_compressor=SimpleNamespace(), quiet_mode=False,
        _should_emit_quiet_tool_messages=lambda: False, _should_start_quiet_spinner=lambda: False)
    dispatch = _resolve_sequential_dispatch(agent, _ToolCallRef("probe", {}, "task", "c1", []), [])
    _assert_literal(dispatch.error_result(ValueError(_TEXT)))


def test_screenshot_captions_are_masked_like_other_desktop_text():
    secret = "ghp_" + "Ab3dE6gH9jK2mN5pQ8sT" * 2
    content = {"_multimodal": True, "content": [{"type": "text", "text": f"window {secret}"}],
               "text_summary": f"window {secret}"}
    message = make_tool_result_message("computer_use", content, "call-1")
    assert secret not in json.dumps(message["content"])
