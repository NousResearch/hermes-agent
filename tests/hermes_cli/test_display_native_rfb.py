"""Actual RFB WebSocket route with existing single-use tickets and native lease checks."""
import hermes_bootstrap
import struct

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from PIL import Image

from hermes_constants import get_hermes_home
from hermes_cli.dashboard_auth import ws_tickets
from hermes_cli.web_routers import display
from tests.waiting import wait_until
from bots.desktop import lease, native_rfb
from bots.desktop.native_rfb_protocol import VERSION, PixelFormat


@pytest.fixture
def endpoint(monkeypatch):
    calls = []
    class Desktop:
        def __init__(self, viewer):self.viewer = viewer
        def _lease(self):return lease.get()
        def frame(self):return Image.new('RGB', (1600, 900), 'red'), lease.get().epoch
        def may_publish(self, epoch):return lease.get().epoch == epoch
        def key(self, *args):calls.append((get_hermes_home(), args))
        def close(self):calls.append('closed')
        def pointer(self, *args):pass
        def paste(self, *args):pass
    monkeypatch.setattr(native_rfb, 'RfbDesktop', Desktop)
    monkeypatch.setattr(display, '_ws_request_is_allowed', lambda _:True)
    app = FastAPI();app.include_router(display.router)
    ticket = ws_tickets.mint_ticket(user_id='display:viewer', provider='bot-desktop',
        extra={'hermes_home':str(get_hermes_home()),'viewer_id':'viewer','transport':'native-rfb-v1'})
    return TestClient(app), '/api/display/ws?display_ticket='+ticket, calls


def handshake(ws, version=VERSION):
    assert ws.receive_bytes() == VERSION
    ws.send_bytes(version[:4]);ws.send_bytes(version[4:])
    assert ws.receive_bytes() == (b'\x00\x00\x00\x01' if version == b'RFB 003.003\n' else b'\x01\x01')
    if version != b'RFB 003.003\n':
        ws.send_bytes(b'\x01')
        if version == VERSION:assert ws.receive_bytes() == b'\x00'*4
    ws.send_bytes(b'\x00')
    init = ws.receive_bytes()
    assert struct.unpack('>HH', init[:4]) == (1600, 900)
    return init


@pytest.mark.parametrize('version',[VERSION,b'RFB 003.003\n',b'RFB 003.007\n'])
def test_fragmented_handshake_standard_frame_and_profile_scope(endpoint, version):
    client, path, calls = endpoint
    with client.websocket_connect(path) as ws:
        handshake(ws,version)
        ws.send_bytes(b'\x00\x00\x00\x00'+PixelFormat().wire())
        ws.send_bytes(struct.pack('>BBHi',2,0,1,7))
        ws.send_bytes(struct.pack('>BB4H',3,0,0,0,1600,900))
        frame=ws.receive_bytes();assert frame[16] == 0x90
        ws.send_bytes(struct.pack('>BBHI',4,1,0,ord('x')))
        ws.send_bytes(struct.pack('>BB4H',3,1,0,0,1,1));ws.receive_bytes()
        ws.close()
        wait_until(lambda: 'closed' in calls, timeout=5)
    assert calls == [(get_hermes_home(),(True,ord('x'))),'closed']
    with client.websocket_connect(path) as used:
        with pytest.raises(WebSocketDisconnect) as exc:used.receive_bytes()
        assert exc.value.code == 4401
    client.close()


def test_oversized_clipboard_closes_without_delivery(endpoint):
    client,path,calls=endpoint
    with client.websocket_connect(path) as ws:
        handshake(ws)
        ws.send_bytes(b'\x06\x00\x00\x00'+struct.pack('>I',0x7fffffff))
        with pytest.raises(WebSocketDisconnect) as exc:ws.receive_bytes()
        assert exc.value.code == 1003
    assert calls == ['closed']
    client.close()


def test_signout_refuses_rfb_before_frame(endpoint, monkeypatch):
    client,path,calls=endpoint
    monkeypatch.setattr(display,'_signed_out',lambda *_:True)
    with client.websocket_connect(path) as ws:
        with pytest.raises(WebSocketDisconnect) as exc:ws.receive_bytes()
        assert exc.value.code == 4401
    assert calls == []
    client.close()

@pytest.mark.parametrize('code,keeps_lease', [(1000,False),(1006,True)])
def test_clean_close_hands_back_but_dropped_link_keeps_exclusion(endpoint,code,keeps_lease):
    client,path,calls=endpoint
    lease.acquire('viewer')
    with client.websocket_connect(path) as ws:
        handshake(ws)
        ws.close(code=code)
        wait_until(lambda: 'closed' in calls, timeout=5)
        if not keeps_lease:
            wait_until(lambda: lease.get().holder == lease.AGENT, timeout=5)
    assert (lease.get().holder == lease.HUMAN) == keeps_lease
    client.close()


def test_signout_after_handshake_closes_idle_viewer(endpoint,monkeypatch):
    client,path,calls=endpoint
    with client.websocket_connect(path) as ws:
        handshake(ws)
        monkeypatch.setattr(display,'_signed_out',lambda *_:True)
        with pytest.raises(WebSocketDisconnect) as exc:ws.receive_bytes()
        assert exc.value.code == 4401
    assert calls == ['closed']
    client.close()


def test_raw_frame_uses_bounded_websocket_messages(endpoint):
    client, path, calls = endpoint
    with client.websocket_connect(path) as ws:
        handshake(ws)
        ws.send_bytes(struct.pack('>BB4H', 3, 0, 0, 0, 1600, 900))
        expected_size = 16 + 1600 * 900 * 4
        parts, received = [], 0
        while received < expected_size:
            part = ws.receive_bytes()
            assert 0 < len(part) <= 64 * 1024
            parts.append(part)
            received += len(part)
        frame = b''.join(parts)
        assert received == expected_size
        assert frame[:16] == b'\x00\x00\x00\x01' + struct.pack('>4Hi', 0, 0, 1600, 900, 0)
        assert frame[16:] == bytes((0, 0, 255, 0)) * (1600 * 900)
        ws.close()
        wait_until(lambda: 'closed' in calls, timeout=5)
    client.close()
