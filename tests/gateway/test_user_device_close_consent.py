"""Closing a chat never asks the user for consent to clean up ``computer_use(device="user")``.

Real: tool dispatch, the session's device route, the device environment, the driver session and the gateway's
close lifecycle. Synthetic: the Desktop app and its cua-driver (no shell runs).
"""
import asyncio
import json

import pytest

from tests.gateway import test_user_device_bridge as bridge_harness

device_chat = bridge_harness.device_chat

_WINDOW = {"app_name": "Synth", "pid": 41, "window_id": 7, "title": "Synth", "is_on_screen": True,
           "on_current_space": True, "z_index": 1, "bounds": {"x": 0, "y": 0, "width": 400, "height": 300}}
_SCHEMA = {"type": "object", "properties": {k: {} for k in ("pid", "window_id", "session")}}
_TOOLS = [{"name": n, "inputSchema": _SCHEMA} for n in ("list_windows", "get_window_state", "start_session", "end_session")]


def _driver_prints(command):
    if "cua-driver mcp" in command:
        return {"jsonrpc": "2.0", "id": 2, "result": {"tools": _TOOLS}}
    if "call list_windows" in command:
        return {"windows": [_WINDOW]}
    if "call get_window_state" in command:
        return {"window_id": 7, "pid": 41, "element_count": 0, "elements": [], "tree_markdown": ""}
    return {}


class _Desktop(bridge_harness._DesktopDevice):
    """Runs a command only on a grant it still knows. Once ``closing``, a consent card waits for ``person``."""

    def __init__(self, loop, scope):
        super().__init__(loop, scope=scope)
        self.closing = False
        self.ran, self.cards = [], 0

    def _authorize(self, params):
        if self.closing:
            self.cards += 1
        return super()._authorize(params)

    def _exec(self, params):
        if params["grant"] not in self.grants:
            return {"error": {"code": 4403, "message": "no such grant"}}
        if self.closing:
            self.ran.append(params["command"])
        return {"result": {"output": json.dumps(_driver_prints(params["command"])), "exit_code": 0, "truncated": False}}


def _capture(chat):
    from approval.context import reset_current_session_key, set_current_session_key
    from gateway.session_authorities import owner_scope
    from tools.calls import handle_function_call

    token = set_current_session_key(f"agent:main:local:{chat.session_id}")
    try:
        with owner_scope(chat.authority):
            result = handle_function_call("computer_use", {"action": "capture", "mode": "ax", "app": "Synth", "device": "user"},
                                          task_id=chat.session_id, session_id=chat.session_id)
    finally:
        reset_current_session_key(token)
    return json.JSONDecoder().raw_decode(result)[0]


async def close_chat(device_chat, tmp_path, case):
    """Capture the user's screen, bring about *case*, close the chat; what the app saw during the close."""
    from gateway import user_device_bridge
    from gateway.session_authorities import owner_scope
    from gateway.session_viewer_close import _run_close_lifecycle
    from tools.computer_use import tool as cu
    from tools.terminal_tool import cleanup_all_environments
    from tui_gateway.connection_capabilities import apply_client_capabilities

    client = _Desktop(asyncio.get_running_loop(), "once" if "once" in case else "session")
    chat = await device_chat(client)
    descriptor = {**bridge_harness._descriptor(tmp_path, chat.work), "computer_use": True}
    apply_client_capabilities(client, {"device": descriptor})
    turn = user_device_bridge.bind_turn(bridge_harness._turn(chat))
    try:
        captured = await asyncio.to_thread(_capture, chat)
        assert not captured.get("error"), captured
        backend, = cu._backends.values()
        assert backend._session._started
        user_device_bridge.release_turn(turn)

        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        live = chat.authority.sessions[chat.session_id]
        if "ttl" in case:
            route.grants._session = (route.grants.standing(), 0.0)  # already expired
        if "forgot" in case:
            client.grants.clear()
        if "env_gone" in case:
            await asyncio.to_thread(cleanup_all_environments)
        client.closing, client.deny = True, True
        with owner_scope(chat.authority):
            await _run_close_lifecycle(chat.authority, live, chat.session_id, "local", "session_close")
        return {"case": case, "cards": client.cards,
                "end_session": sum("call end_session" in c for c in client.ran),
                "daemon_stop": sum("cua-driver stop" in c for c in client.ran),
                "released": not cu._backends}
    finally:
        client.closing = False
        client.closed = True
        user_device_bridge.release_turn(turn)
        await bridge_harness._close(chat)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["once", "ttl", "forgot", "once_env_gone"])
async def test_closing_a_chat_with_no_usable_grant_asks_nothing(device_chat, tmp_path, case):
    seen = await close_chat(device_chat, tmp_path, case)
    assert (seen["cards"], seen["end_session"], seen["daemon_stop"], seen["released"]) == (0, 0, 0, True), seen


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["valid", "valid_env_gone"])
async def test_closing_a_chat_with_a_held_grant_still_stops_the_driver(device_chat, tmp_path, case):
    seen = await close_chat(device_chat, tmp_path, case)
    assert (seen["cards"], seen["end_session"], seen["daemon_stop"], seen["released"]) == (0, 1, 1, True), seen
