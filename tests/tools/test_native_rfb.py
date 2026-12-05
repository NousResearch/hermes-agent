"""RFB colours, fragmented messages and native input share the existing lease boundary."""
import base64
import io
import struct
import zlib
from types import SimpleNamespace

import pytest
from PIL import Image

from bots.desktop import lease, native, native_desktop
from bots.desktop.native_rfb import RfbDesktop
from bots.desktop.native_rfb_protocol import Encoder, PixelFormat
from tools.computer_use.backend import ActionResult, CaptureResult


def test_pixels_and_zlib_stream_are_valid_across_frames():
    image = Image.new('RGB', (2, 1), (255, 0, 128))
    assert PixelFormat().pixels(image) == b'\x80\x00\xff\x00' * 2
    rgb565 = PixelFormat(16, 16, 1, 1, 31, 63, 31, 11, 5, 0)
    assert PixelFormat.parse(rgb565.wire()).pixels(image) == b'\xf8\x0f' * 2
    encoder = Encoder(); encoder.encodings = {6}
    inflater = zlib.decompressobj()
    for _ in range(2):
        frame = encoder.update(image, (0, 0, 2, 1))
        assert struct.unpack('>i', frame[12:16])[0] == 6
        length = int.from_bytes(frame[16:20], 'big')
        assert len(frame[20:]) == length
        assert inflater.decompress(frame[20:]) == PixelFormat().pixels(image)


def test_tight_jpeg_and_invalid_pixel_format():
    encoder = Encoder();encoder.encodings = {7}
    frame = encoder.update(Image.new('RGB', (8, 8), 'red'), (0, 0, 8, 8))
    assert frame[16] == 0x90
    length, shift, i = 0, 0, 17
    while True:
        byte = frame[i];i += 1
        length |= (byte & (255 if shift == 14 else 127)) << shift
        if byte < 128 or shift == 14:break
        shift += 7
    assert len(frame[i:]) == length
    with Image.open(io.BytesIO(frame[i:])) as image:
        assert image.size == (8, 8)
        assert image.getpixel((0, 0))[0] > 240
    with pytest.raises(ValueError):
        PixelFormat.parse(PixelFormat(rs=8).wire())


@pytest.fixture
def desktop(monkeypatch):
    buf = io.BytesIO();Image.new('RGB', (200, 100), 'red').save(buf, 'PNG')
    capture = CaptureResult(mode='vision', width=200, height=100, png_b64=base64.b64encode(buf.getvalue()).decode())
    calls = []
    backend = SimpleNamespace(stop=lambda:None)
    monkeypatch.setattr(native, 'running', lambda:True)
    monkeypatch.setattr(native, 'desktop_mode', lambda:True)
    monkeypatch.setattr(native.NativeViewer, '_backend', lambda _:backend)
    monkeypatch.setattr(native_desktop, 'capture', lambda _:capture)
    def send(_backend, message, size):
        calls.append(message)
        return ActionResult(ok=True, action=message['type'])
    monkeypatch.setattr(native_desktop, 'send_input', send)
    return RfbDesktop('viewer'), calls


def test_view_only_then_takeover_keys_pointer_and_handback(desktop):
    adapter, calls = desktop
    adapter.frame();adapter.key(True, ord('a'));assert calls == []
    lease.acquire('viewer')
    adapter.key(True, ord('a'));assert calls == [], 'old epoch cannot control'
    adapter.frame()
    adapter.key(True, 0xffeb);adapter.key(True, ord('l'));adapter.key(False, 0xffeb)
    adapter.pointer(1, 800, 450);adapter.pointer(0, 800, 450)
    adapter.paste(b'hello')
    assert calls[0] == {'type':'key', 'key':'cmd+l', 'frame_id':calls[0]['frame_id']}
    assert calls[1]['type'] == 'click' and .49 < calls[1]['x'] < .51
    assert calls[2]['text'] == 'hello'
    lease.release('viewer');adapter.key(True, ord('b'));assert len(calls) == 3
    lease.acquire('other')
    image, _ = adapter.frame()
    assert image.getpixel((800, 450)) == (0, 0, 0), 'foreign human content is hidden'
    assert adapter.modifiers == set() and adapter.image is None


def test_drag_geometry_and_unknown_action_do_not_replay(desktop, monkeypatch):
    adapter, calls = desktop
    lease.acquire('viewer');adapter.frame()
    adapter.pointer(1, 400, 400)
    with pytest.raises(ValueError, match='drag'):
        adapter.pointer(0, 800, 400)
    assert calls == []
    def uncertain(*args):
        calls.append('uncertain')
        return ActionResult(ok=False, action='text', message='outcome unknown')
    monkeypatch.setattr(native_desktop, 'send_input', uncertain)
    with pytest.raises(RuntimeError):adapter.paste(b'once')
    with pytest.raises(ValueError):adapter.paste(b'no replay')
    assert calls == ['uncertain']


def test_native_thumbnail_respects_human_control(desktop,monkeypatch):
    from bots.desktop import native_preview, thumbnail
    monkeypatch.setattr(native,'enabled',lambda:True)
    result = thumbnail.thumbnail_data_url((100,100))
    with Image.open(io.BytesIO(base64.b64decode(result.split(',',1)[1]))) as image:
        assert image.size == (100,50)
    lease.acquire('viewer')
    assert native_preview.thumbnail((100,100),72) is None


def test_mac_browser_command_and_option_mapping(desktop):
    adapter,calls=desktop
    lease.acquire('viewer');adapter.frame()
    adapter.mac_browser_keyboard=True
    adapter.key(True,0xffe9);adapter.key(True,ord('a'));adapter.key(False,0xffe9)
    adapter.key(True,0xff7e);adapter.key(True,0xff51);adapter.key(False,0xff7e)
    assert calls[0]['key']=='cmd+a'
    assert calls[1]['key']=='alt+left'


def test_cursor_pseudo_rect_is_sent_once_when_supported():
    import struct
    from bots.desktop.native_rfb_protocol import CURSOR_PSEUDO_ENCODING
    image = Image.new('RGB', (4, 4), 'blue')
    plain = Encoder(); plain.encodings = {0}
    assert struct.unpack('>H', plain.update(image, (0, 0, 4, 4))[2:4])[0] == 1
    encoder = Encoder(); encoder.encodings = {0, CURSOR_PSEUDO_ENCODING}
    first = encoder.update(image, (0, 0, 4, 4))
    assert struct.unpack('>H', first[2:4])[0] == 2
    hx, hy, w, h, enc = struct.unpack('>4Hi', first[4:16])
    assert (hx, hy, w, h, enc) == (7, 7, 15, 15, CURSOR_PSEUDO_ENCODING)
    pixels, mask = w * h * 4, ((w + 7) // 8) * h
    assert struct.unpack('>4Hi', first[16 + pixels + mask:28 + pixels + mask])[:4] == (0, 0, 4, 4)
    assert struct.unpack('>H', encoder.update(image, (0, 0, 4, 4))[2:4])[0] == 1


def test_mac_pointer_is_drawn_into_rfb_frame():
    from bots.desktop.native_rfb import draw_pointer
    canvas = Image.new('RGB', (200, 100), 'red')
    draw_pointer(canvas, {'x': 0.5, 'y': 0.5}, (0, 0, 200, 100))
    colours = {canvas.getpixel((x, y)) for x in range(99, 112) for y in range(49, 70)}
    assert (0, 0, 0) in colours and (255, 255, 255) in colours
    untouched = Image.new('RGB', (20, 20), 'red')
    for bad in (None, {}, {'x': 2, 'y': 0}, {'x': 'a', 'y': 1}):
        draw_pointer(untouched, bad, (0, 0, 20, 20))
    assert set(untouched.getdata()) == {(255, 0, 0)}
