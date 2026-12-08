"""The native viewer worker uses the real rebound gateway profile context."""
import hermes_bootstrap  # activate PM before the test home I/O guard, as tui_gateway/conftest.py does
import json
from pathlib import Path

import pytest

from hermes_constants import get_hermes_home
from hermes_cli.web_routers.display_native import bridge_native
from bots.desktop import native, placement


@pytest.mark.asyncio
async def test_worker_binds_full_profile_scope_and_releases_only_own_lease(tmp_path, monkeypatch):
    home = tmp_path / 'secondary'; home.mkdir()
    (home / 'config.yaml').write_text('terminal:\n  backend: ssh\n')
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    seen = []

    class Viewer:
        def __init__(self, viewer_id):
            assert viewer_id == 'ticket-viewer'
        def dispatch(self, message):
            seen.append((get_hermes_home(), placement.resolve().backend))
            return {'type': 'empty', 'windows': []}
        def close(self):
            seen.append((get_hermes_home(), 'closed'))

    class Socket:
        def __init__(self):
            self.events = iter([{'type': 'websocket.receive', 'text': json.dumps({'type': 'frame'})},
                                {'type': 'websocket.disconnect', 'code': 1000}])
            self.sent = []
        async def receive(self):
            return next(self.events)
        async def send_json(self, message):
            self.sent.append(message)

    monkeypatch.setattr(native, 'NativeViewer', Viewer)
    before = get_hermes_home()
    ws = Socket()
    await bridge_native(ws, {'hermes_home': str(home), 'viewer_id': 'ticket-viewer'})
    assert ws.sent == [{'type': 'empty', 'windows': []}]
    assert seen == [(home, 'ssh'), (home, 'closed')]
    assert get_hermes_home() == before


@pytest.mark.asyncio
async def test_signed_out_viewer_cannot_capture(monkeypatch, tmp_path):
    from hermes_cli.web_routers import display
    seen = []
    class Viewer:
        def __init__(self, viewer_id):
            pass
        def dispatch(self, message):
            raise AssertionError("revoked viewer must not capture")
        def close(self):
            seen.append("closed")
    class Socket:
        async def receive(self):
            return {"type": "websocket.receive", "text": '{"type":"frame"}'}
        async def close(self, **kwargs):
            seen.append(kwargs["code"])
    monkeypatch.setattr(native, 'NativeViewer', Viewer)
    monkeypatch.setattr(display, '_signed_out', lambda *_: True)
    await bridge_native(Socket(), {'hermes_home': str(tmp_path), 'viewer_id': 'revoked'})
    assert seen == [4401, "closed"]


class _Viewer:
    calls = []
    def __init__(self, viewer_id):
        pass
    def dispatch(self, message):
        import time
        _Viewer.calls.append(time.monotonic())
        return {'type': 'empty', 'windows': []}
    def close(self):
        pass


@pytest.mark.asyncio
async def test_frame_requests_are_paced_server_side(monkeypatch, tmp_path):
    from hermes_cli.web_routers import display_native
    monkeypatch.setattr(native, 'NativeViewer', _Viewer)
    monkeypatch.setattr(display_native, 'FRAME_INTERVAL', 0.05)
    _Viewer.calls = []
    class Socket:
        def __init__(self):
            self.events = iter([{'type': 'websocket.receive', 'text': '{"type":"frame"}'}] * 4
                               + [{'type': 'websocket.disconnect', 'code': 1000}])
        async def receive(self):
            return next(self.events)
        async def send_json(self, message):
            pass
    await bridge_native(Socket(), {'hermes_home': str(tmp_path), 'viewer_id': 'v'})
    gaps = [b - a for a, b in zip(_Viewer.calls, _Viewer.calls[1:])]
    assert len(_Viewer.calls) == 4 and min(gaps) >= 0.045


@pytest.mark.asyncio
async def test_idle_viewer_is_closed_and_slot_released(monkeypatch, tmp_path):
    import asyncio
    from hermes_cli.web_routers import display_native
    monkeypatch.setattr(native, 'NativeViewer', _Viewer)
    monkeypatch.setattr(display_native, 'IDLE_TIMEOUT', 0.05)
    closed = []
    silent = asyncio.Event()  # the viewer never speaks; set at teardown so nothing outlives the test
    class Socket:
        async def receive(self):
            await silent.wait()
        async def close(self, **kwargs):
            closed.append(kwargs['code'])
    try:
        await asyncio.wait_for(bridge_native(Socket(), {'hermes_home': str(tmp_path), 'viewer_id': 'idle'}), timeout=10)
    finally:
        silent.set()
    assert closed == [1001] and str(tmp_path) not in display_native._live


@pytest.mark.asyncio
async def test_viewers_per_profile_are_capped(monkeypatch, tmp_path):
    import asyncio
    from hermes_cli.web_routers import display_native
    monkeypatch.setattr(native, 'NativeViewer', _Viewer)
    monkeypatch.setattr(display_native, 'MAX_VIEWERS', 2)
    gate = asyncio.Event()
    closed = []
    class Held:
        async def receive(self):
            await gate.wait()
            return {'type': 'websocket.disconnect', 'code': 1000}
    class Extra:
        async def close(self, **kwargs):
            closed.append(kwargs['code'])
    info = {'hermes_home': str(tmp_path), 'viewer_id': 'v'}
    held = [asyncio.create_task(bridge_native(Held(), info)) for _ in range(2)]
    await asyncio.sleep(0)
    await bridge_native(Extra(), info)
    assert closed == [1013]
    gate.set(); await asyncio.gather(*held)
    assert str(tmp_path) not in display_native._live


@pytest.mark.asyncio
async def test_rfb_and_window_viewers_share_one_budget(monkeypatch, tmp_path):
    from hermes_cli.web_routers import display_native, display_native_rfb
    monkeypatch.setattr(display_native, 'MAX_VIEWERS', 1)
    home = str(tmp_path)
    assert display_native.claim_viewer(home)
    closed = []
    class Socket:
        async def close(self, **kwargs):
            closed.append(kwargs['code'])
    def must_not_start(*a, **k):
        raise AssertionError('over-budget RFB viewer must not start a driver session')
    monkeypatch.setattr(display_native_rfb, 'RfbConnection', must_not_start)
    await display_native_rfb.bridge_native_rfb(Socket(), {'hermes_home': home, 'viewer_id': 'v'})
    assert closed == [1013] and display_native._live[home] == 1
    display_native.release_viewer(home)
    assert home not in display_native._live
