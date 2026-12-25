"""The /api/ws handler is imported off the loop before READY, and a failed or hung import never holds READY."""
import asyncio
import importlib.util
import sys
import threading
from types import SimpleNamespace

import pytest

from gateway import run_api


@pytest.fixture
def unloaded(monkeypatch):
    """``tui_gateway.ws`` absent from sys.modules; record which thread imports it."""
    import tui_gateway
    seen = {}

    async def handle(ws, **kwargs):
        seen["served"] = (ws, asyncio.get_running_loop(), kwargs["auth_identity"])

    # Catch both a direct import and import_module. Undo both attributes even if the
    # module was originally absent, so the stub cannot leak to later attach tests.
    class SocketLoader:
        def find_spec(self, fullname, path, target=None):
            if fullname == "tui_gateway.ws":
                return importlib.util.spec_from_loader(fullname, self)

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            seen["thread"] = threading.current_thread()
            module.handle_ws = handle

    monkeypatch.setitem(sys.modules, "tui_gateway.ws", None)
    del sys.modules["tui_gateway.ws"]
    monkeypatch.setattr(tui_gateway, "ws", None, raising=False)
    monkeypatch.setattr(sys, "meta_path", [SocketLoader(), *sys.meta_path])
    return seen


@pytest.mark.asyncio
async def test_preload_imports_off_the_event_loop(unloaded):
    await run_api.await_session_socket_preload(run_api.preload_session_socket())
    assert unloaded["thread"] is not threading.main_thread()


@pytest.mark.asyncio
async def test_failed_preload_never_fails_startup(caplog):
    async def boom():
        raise ImportError("broken handler")
    await run_api.await_session_socket_preload(asyncio.ensure_future(boom()))
    assert "loads on first attach" in caplog.text


@pytest.mark.asyncio
async def test_a_hung_preload_never_holds_ready(caplog):
    hang = asyncio.ensure_future(asyncio.Event().wait())
    await run_api.await_session_socket_preload(hang, timeout=0.05)
    assert "publishing READY" in caplog.text and not hang.cancelled()
    hang.cancel()


@pytest.mark.asyncio
async def test_an_attach_never_imports_the_handler_on_the_event_loop(unloaded):
    """An import still running past READY must not block the loop for the first attach."""
    await run_api.session_socket_handler()
    assert unloaded["thread"] is not threading.main_thread()


@pytest.mark.asyncio
async def test_dashboard_attach_loads_off_loop_and_serves_on_the_owner_loop(unloaded):
    """An authenticated dashboard socket can be the first consumer of the same cold module."""
    from hermes_cli.web_routers.chat_ws import _gateway_ws_in_process

    ws = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()), _hermes_auth_identity={"user_id": "owner"})
    await _gateway_ws_in_process(ws)
    assert unloaded["thread"] is not threading.current_thread()
    assert unloaded["served"] == (ws, asyncio.get_running_loop(), {"user_id": "owner", "profile_scope": "host"})


@pytest.mark.asyncio
async def test_a_preload_never_awaited_logs_no_unretrieved_exception(monkeypatch):
    """A startup that raises before awaiting the preload: its failure is not an asyncio warning."""
    import gc
    import importlib

    def boom(name, *args, **kwargs):
        raise ImportError("broken handler")
    monkeypatch.delitem(sys.modules, "tui_gateway.ws", raising=False)
    monkeypatch.setattr(importlib, "import_module", boom)
    seen = []
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "call_exception_handler", seen.append)
    task = run_api.preload_session_socket()
    assert task is not None
    await asyncio.wait({task})
    del task
    gc.collect()
    assert not [c for c in seen if "never retrieved" in c.get("message", "")]


def _attach_scope(ticket):
    return {'type': 'websocket', 'path': '/api/ws', 'scheme': 'ws', 'query_string': b'',
            'client': ('127.0.0.1', 1234), 'server': ('127.0.0.1', 9999),
            'headers': [(b'sec-websocket-protocol', ('hermes-gateway-v1, hermes-gateway-ticket.' + ticket).encode())],
            'subprotocols': ['hermes-gateway-v1', 'hermes-gateway-ticket.' + ticket]}


async def _attach_while_loading(tmp_path, monkeypatch, *, during_load, purpose='interactive'):
    """Attach over the real ``/api/ws`` admission with a redeemed ticket; ``during_load(runner)`` runs
    while the handler fetch is pending. Returns (whether the handler ran, the ASGI messages sent)."""
    from gateway.run_api import GatewayRuntimeAPI
    from gateway.runtime_bootstrap import TicketStore
    from hermes_cli import web_server as web
    from hermes_cli import web_server_chat

    tickets = TicketStore('owner', [str(tmp_path)])
    ticket = tickets.mint(profile_id=str(tmp_path), subject='human', purpose=purpose)
    authority = SimpleNamespace(persistence=SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path.resolve())),
                                profile_id=str(tmp_path), runner=None)
    runner = SimpleNamespace(_draining=False, session_runtime_descriptor={'state': 'ready'},
                             session_authority=authority, session_ticket_store=tickets)
    handled, sent = [], []

    async def loading_handler():
        during_load(runner)
        async def handle(ws, **kwargs):
            handled.append(True)
            await ws.close()
        return handle
    monkeypatch.setattr(run_api, 'session_socket_handler', loading_handler)
    monkeypatch.setattr(web, '_DASHBOARD_EMBEDDED_CHAT_ENABLED', True)
    monkeypatch.setattr(web_server_chat, '_ws_request_is_allowed', lambda ws: True)

    async def fallback(*args):
        pytest.fail('a native ticket must not enter the legacy fallback')
    incoming = iter([{'type': 'websocket.connect'}])
    async def receive(): return next(incoming)
    async def send(value): sent.append(value)
    await GatewayRuntimeAPI(fallback, runner, web.app)(_attach_scope(ticket), receive, send)
    return bool(handled), sent


@pytest.mark.asyncio
async def test_an_attach_counts_as_a_client_while_its_handler_is_still_loading(tmp_path, monkeypatch):
    """The ticket is redeemed before the handler fetch yields: an idle check in that gap must still
    see this client, or an idle-exit gateway shuts down under its first connection."""
    from gateway import run_idle_exit
    seen = []
    handled, _ = await _attach_while_loading(
        tmp_path, monkeypatch, during_load=lambda runner: seen.append(run_idle_exit._client_busy(runner, window=0.0)))
    assert seen == ['1 client(s) attached'] and handled


@pytest.mark.asyncio
async def test_a_drain_that_began_while_the_handler_loaded_refuses_the_attach(tmp_path, monkeypatch):
    """Admission is re-checked after the fetch: an interactive client is refused (1013) by a drain
    that started while the handler loaded, exactly as if it had arrived after the drain."""
    def drain(runner):
        runner._draining = True
    handled, sent = await _attach_while_loading(tmp_path, monkeypatch, during_load=drain)
    assert not handled and sent[-1] == {'type': 'websocket.close', 'code': 1013, 'reason': ''}
