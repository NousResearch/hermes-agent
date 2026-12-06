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
