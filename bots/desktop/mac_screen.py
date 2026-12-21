"""macOS Agent Screen: an RFB (VNC) server that mirrors this Mac's real display.

Linux Bot Desktop is TigerVNC ``Xvnc`` + Xfce per profile. macOS has no X server mirroring the
native display, so this process serves the Mac's *actual* screen over RFB on a per-profile
``rfb.sock`` (0600) for Hermes Desktop's Screen pane: frames come from cua-driver's
``get_desktop_state`` (ScreenCaptureKit) and the viewer's keyboard/pointer are replayed through
cua-driver (``scope: desktop``) while that viewer holds the lease — the gateway's RFB filter drops
other viewers' input before it ever reaches this socket.

Spawned by :func:`bots.desktop.runtime._start_mac`. Environment:
  HERMES_BD_SOCKET         unix socket path for RFB (required)
  HERMES_BD_ENV_FILE       where to publish the "running" marker
  HERMES_BD_STATE          state dir (frame scratch files)
  HERMES_BD_MAC_MAX_DIM    long-edge cap for captured frames (default 1280)
  HERMES_BD_MAC_FRAME_INTERVAL  seconds between captures while a viewer is attached (default 1.0)
"""

from __future__ import annotations

import base64
import glob
import io
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


def _ensure_pil() -> None:
    """The gateway python is the bare tools interpreter (no venv site-packages unless bootstrapped)."""
    try:
        import PIL  # noqa: F401
        return
    except Exception:
        pass
    pats = (
        os.path.expanduser("~/.hermes/installs/*/environments/*/venv/lib/python3*/site-packages"),
        os.path.expanduser("~/.hermes/hermes-agent/.venv/lib/python3*/site-packages"),
    )
    for pat in pats:
        for path in sorted(glob.glob(pat), reverse=True):
            if path not in sys.path:
                sys.path.append(path)
    try:
        import PIL  # noqa: F401
    except Exception:
        pass


_ensure_pil()
from PIL import Image  # noqa: E402

CUA = os.environ.get("HERMES_BD_CUA_BIN") or "/Applications/CuaDriver.app/Contents/MacOS/cua-driver"
SOCKET_PATH = Path(os.environ.get("HERMES_BD_SOCKET") or (Path.home() / ".hermes" / "bot-desktop" / "rfb.sock"))
ENV_FILE = os.environ.get("HERMES_BD_ENV_FILE")
STATE_DIR = Path(os.environ.get("HERMES_BD_STATE") or SOCKET_PATH.parent)
TMP_DIR = STATE_DIR / "mac-screen"
TMP_FRAME = TMP_DIR / "frame.png"
MAX_DIM = int(os.environ.get("HERMES_BD_MAC_MAX_DIM", "1280") or 1280)
FRAME_INTERVAL = float(os.environ.get("HERMES_BD_MAC_FRAME_INTERVAL", "1.0") or 1.0)
CUA_SESSION = "hermes-bd-mac"
DESKTOP_NAME = "Hermes agent screen (Mac display)"

_cond = threading.Condition()
_state = {"seq": 0, "w": 0, "h": 0, "pixels": None, "clients": 0}
_stop = threading.Event()

# RFB PIXEL_FORMAT: 32bpp, depth 24, little-endian, true-colour, 8 bits/channel,
# red shift 16 / green 8 / blue 0 → little-endian bytes B,G,R,X (PIL "BGRX").
_PIXEL_FORMAT = struct.pack(">BBBBHHHBBBxxx", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0)


def _cua(*argv: str, timeout: float = 15.0) -> None:
    try:
        subprocess.run([CUA, "call", *argv], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       stdin=subprocess.DEVNULL, timeout=timeout)
    except Exception:
        pass


def _capture_once() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    args = json.dumps({"max_image_dimension": MAX_DIM, "screenshot_out_file": str(TMP_FRAME), "session": CUA_SESSION})
    subprocess.run([CUA, "call", "get_desktop_state", args], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=20)
    img = Image.open(TMP_FRAME)
    img.load()
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    raw = img.tobytes("raw", "BGRX")
    with _cond:
        _state.update(pixels=raw, w=w, h=h, seq=_state["seq"] + 1)
        _cond.notify_all()


def _capture_loop() -> None:
    while not _stop.is_set():
        with _cond:
            while _state["clients"] <= 0 and not _stop.is_set():
                _cond.wait(0.5)
        if _stop.is_set():
            break
        try:
            _capture_once()
        except Exception:
            pass
        deadline = time.monotonic() + FRAME_INTERVAL
        with _cond:
            while not _stop.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0 or _state["clients"] <= 0:
                    break
                _cond.wait(rem)


_KEY_NAMES = {
    0xFF08: "delete", 0xFFFF: "delete", 0xFF09: "tab", 0xFF0D: "return", 0xFF1B: "escape",
    0xFF51: "left", 0xFF52: "up", 0xFF53: "right", 0xFF54: "down",
    0xFF50: "home", 0xFF57: "end", 0xFF55: "pageup", 0xFF56: "pagedown",
}


def _inject_key(keysym: int) -> None:
    name = _KEY_NAMES.get(keysym)
    if name:
        _cua("press_key", json.dumps({"scope": "desktop", "key": name, "session": CUA_SESSION}))
        return
    ch = None
    if 0x20 <= keysym <= 0x7E:
        ch = chr(keysym)
    elif (keysym >> 16) == 0x0100:
        try:
            ch = chr(keysym & 0xFFFF)
        except ValueError:
            ch = None
    if ch:
        _cua("type_text", json.dumps({"scope": "desktop", "text": ch, "session": CUA_SESSION}))


def _inject_click(fb_x: int, fb_y: int) -> None:
    # x/y are pixels of the get_desktop_state capture; the shared cua session + capture_id map them
    # back to the full-size screen automatically.
    _cua("click", json.dumps({"scope": "desktop", "x": int(fb_x), "y": int(fb_y), "session": CUA_SESSION}))


class _Client(threading.Thread):
    daemon = True

    def __init__(self, conn: socket.socket) -> None:
        super().__init__(name="mac-rfb-client")
        self.conn = conn
        self.f = conn.makefile("rb")
        self.last_seq = 0
        self._last_mask = 0

    # -- io helpers -----------------------------------------------------------------------------
    def _read(self, n: int) -> bytes:
        data = self.f.read(n)
        if data is None or len(data) != n:
            raise EOFError
        return data

    def _send(self, data: bytes) -> None:
        self.conn.sendall(data)

    # -- main -----------------------------------------------------------------------------------
    def run(self) -> None:
        try:
            self._serve()
        except Exception:
            pass
        finally:
            with _cond:
                _state["clients"] = max(0, _state["clients"] - 1)
            try:
                self.conn.close()
            except OSError:
                pass

    def _serve(self) -> None:
        # Handshake: RFB 3.8, security type None (the gateway filter expects a fixed 14-byte client
        # handshake: 12-byte version + 1-byte security choice + 1-byte ClientInit).
        self._send(b"RFB 003.008\n")
        version = self._read(12)
        if not version.startswith(b"RFB "):
            return
        self._send(bytes([1, 1]))          # one security type: None (1)
        if self._read(1) != b"\x01":
            return
        self._send(struct.pack(">I", 0))   # SecurityResult OK
        self._read(1)                      # ClientInit (shared flag)
        with _cond:
            deadline = time.monotonic() + 3.0
            while _state["w"] == 0 and time.monotonic() < deadline:
                _cond.wait(0.2)
            w, h = _state["w"], _state["h"]
        if not w or not h:
            w, h = 1280, 720
        name = DESKTOP_NAME.encode("utf-8")
        self._send(struct.pack(">HH", w, h) + _PIXEL_FORMAT + struct.pack(">I", len(name)) + name)
        self._loop()

    def _loop(self) -> None:
        while not _stop.is_set():
            msg_type = self._read(1)[0]
            if msg_type == 0:      # SetPixelFormat (assume 32bpp compatible; noVNC keeps ours)
                self._read(19)
            elif msg_type == 2:    # SetEncodings
                self._read(1)
                n = struct.unpack(">H", self._read(2))[0]
                if n:
                    self._read(4 * n)
            elif msg_type == 3:    # FramebufferUpdateRequest
                incremental, _x, _y, _w, _h = struct.unpack(">BHHHH", self._read(9))
                self._send_update(bool(incremental))
            elif msg_type == 4:    # KeyEvent
                down = self._read(1)[0]
                self._read(3)
                keysym = struct.unpack(">I", self._read(4))[0]
                if down:
                    threading.Thread(target=_inject_key, args=(keysym,), daemon=True).start()
            elif msg_type == 5:    # PointerEvent
                mask = self._read(1)[0]
                x, y = struct.unpack(">HH", self._read(4))
                pressed = mask & ~self._last_mask
                self._last_mask = mask
                if pressed:
                    threading.Thread(target=_inject_click, args=(x, y), daemon=True).start()
            elif msg_type == 6:    # ClientCutText (negative length = extended clipboard in RFB 3.8)
                self._read(3)
                n = abs(struct.unpack(">i", self._read(4))[0])
                if n:
                    self._read(n)
            elif msg_type == 150:  # EnableContinuousUpdates (not advertised; consume)
                self._read(9)
            elif msg_type == 248:  # Fence
                rest = self._read(8)
                n = rest[7]
                if n:
                    self._read(n)
            elif msg_type == 251:  # SetDesktopSize (ignored: fixed size mirror)
                rest = self._read(7)
                n = rest[5]
                if n:
                    self._read(16 * n)
            else:
                return

    def _send_update(self, incremental: bool) -> None:
        deadline = time.monotonic() + (1.0 if incremental else 3.0)
        with _cond:
            while True:
                seq, pixels, w, h = _state["seq"], _state["pixels"], _state["w"], _state["h"]
                fresh = pixels is not None and (not incremental or seq > self.last_seq)
                if fresh or time.monotonic() >= deadline:
                    break
                _cond.wait(min(0.25, max(0.01, deadline - time.monotonic())))
        if pixels is None or (incremental and seq <= self.last_seq):
            # "nothing new" update: zero rectangles
            self._send(struct.pack(">BBH", 0, 0, 0))
            return
        self.last_seq = seq
        header = struct.pack(">BBH", 0, 0, 1) + struct.pack(">HHHHi", 0, 0, w, h, 0)
        self._send(header)
        self._send(pixels)


def serve() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    SOCKET_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        SOCKET_PATH.unlink()
    except OSError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(SOCKET_PATH))
    os.chmod(SOCKET_PATH, 0o600)
    srv.listen(8)
    srv.settimeout(0.5)

    def _term(_signum, _frame):
        _stop.set()
        with _cond:
            _cond.notify_all()

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)

    threading.Thread(target=_capture_loop, name="mac-rfb-capture", daemon=True).start()
    if ENV_FILE:
        try:
            Path(ENV_FILE).write_text("HERMES_BD_MAC=1\n", encoding="utf-8")
        except OSError:
            pass
    try:
        while not _stop.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with _cond:
                _state["clients"] += 1
                _cond.notify_all()
            _Client(conn).start()
    finally:
        _stop.set()
        try:
            srv.close()
        except OSError:
            pass
        try:
            SOCKET_PATH.unlink()
        except OSError:
            pass


def thumbnail_data_url(max_size: tuple[int, int] = (960, 600), quality: int = 72):
    """One JPEG grab of the Mac display as a data URL (for Hermes Desktop's Screen hero)."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp = TMP_DIR / f"thumb-{os.getpid()}.png"
    cap = max(960, int(max_size[0] * 1.5))
    args = json.dumps({"max_image_dimension": cap, "screenshot_out_file": str(tmp), "session": CUA_SESSION})
    try:
        subprocess.run([CUA, "call", "get_desktop_state", args], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=20)
        img = Image.open(tmp)
        img.load()
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    img.thumbnail(tuple(max_size))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


if __name__ == "__main__":
    serve()
