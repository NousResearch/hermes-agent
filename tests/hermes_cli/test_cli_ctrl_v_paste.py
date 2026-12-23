"""Ctrl+V in a terminal that sends the raw key instead of pasting, as the classic Windows console does (#169004)."""
from __future__ import annotations

import subprocess
import sys

import pytest
from prompt_toolkit.application import Application, create_app_session
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import BufferControl, Layout, Window
from prompt_toolkit.output import DummyOutput


def _press_ctrl_v(monkeypatch, clipboard: str, draft: str = "", cursor: int = 0, image: bool = False):
    """Send a real 0x16 through prompt_toolkit; return the draft, its cursor and how often an image was looked for."""
    from cli import HermesCLI

    shell = object.__new__(HermesCLI)
    shell.config = {}
    looked_for_image = []
    shell._try_attach_clipboard_image = lambda: looked_for_image.append(1) or image
    monkeypatch.setattr("hermes_cli.cli_tui_mixin.read_clipboard_text", lambda: clipboard)

    keys = KeyBindings()
    keys.add("c-v")(shell._tui_handle_ctrl_v)
    keys.add(Keys.BracketedPaste, eager=True)(shell._tui_handle_paste)
    keys.add("c-x")(lambda event: event.app.exit())
    buf = Buffer()
    buf.insert_text(draft)
    buf.cursor_position = cursor
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        app = Application(layout=Layout(Window(BufferControl(buf))), key_bindings=keys)
        pipe.send_text("\x16z\x18")  # a key typed right after Ctrl+V lands after the text
        app.run()
    return buf.text, buf.cursor_position, len(looked_for_image)


def test_ctrl_v_inserts_clipboard_text_at_the_cursor_like_a_terminal_paste(monkeypatch):
    """No image lookup: on Windows that takes seconds and blocks the prompt."""
    assert _press_ctrl_v(monkeypatch, "one\r\ntwo árvíz 🎉", "say  now", 4) == ("say one\ntwo árvíz 🎉z now", 20, 0)


def test_ctrl_v_without_clipboard_text_still_attaches_an_image(monkeypatch):
    assert _press_ctrl_v(monkeypatch, "", "draft", 5, image=True) == ("draftz", 6, 1)


# A window station has its own clipboard, so the developer's is never touched.
_PRIVATE_STATION = r"""
import ctypes, faulthandler, sys
from ctypes import wintypes
faulthandler.dump_traceback_later(40, exit=True)
u, k = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("kernel32", use_last_error=True)
u.CreateWindowStationW.restype = k.GlobalAlloc.restype = k.GlobalLock.restype = ctypes.c_void_p
u.CreateWindowStationW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
u.SetProcessWindowStation.argtypes = k.GlobalLock.argtypes = k.GlobalUnlock.argtypes = [ctypes.c_void_p]
u.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
k.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
station = u.CreateWindowStationW(None, 0, 0x37F, None)  # unnamed: the same one for every process of this login
assert station and u.SetProcessWindowStation(station), ctypes.get_last_error()
"""

_HOLD = _PRIVATE_STATION + r"""
# Only a holder with a window keeps others out, and a window needs a desktop.
u.CreateDesktopW.restype = u.CreateWindowExW.restype = ctypes.c_void_p
u.CreateDesktopW.argtypes = [wintypes.LPCWSTR] + [ctypes.c_void_p] * 2 + [wintypes.DWORD] * 2 + [ctypes.c_void_p]
u.CreateWindowExW.argtypes = ([wintypes.DWORD] + [wintypes.LPCWSTR] * 2 + [wintypes.DWORD] + [ctypes.c_int] * 4
                              + [ctypes.c_void_p] * 4)
u.SetThreadDesktop.argtypes = u.OpenClipboard.argtypes = [ctypes.c_void_p]
assert u.SetThreadDesktop(u.CreateDesktopW("hermes-test", None, None, 0, 0x1FF, None))
window = u.CreateWindowExW(0, "STATIC", None, 0, 0, 0, 0, 0, -3, None, None, None)
assert window and u.OpenClipboard(window)
print("held", flush=True)
sys.stdin.readline()
u.CloseClipboard()
print("released", flush=True)
"""

_READ = _PRIVATE_STATION + r"""
import subprocess, types
import hermes_cli.clipboard
from hermes_cli.clipboard import read_clipboard_text
UNICODE, DIB = 13, 8

def put(fmt, data):
    assert u.OpenClipboard(None) and u.EmptyClipboard()
    if data:
        handle = k.GlobalAlloc(2, len(data))
        ctypes.memmove(k.GlobalLock(handle), data, len(data))
        k.GlobalUnlock(handle)
        assert u.SetClipboardData(fmt, handle)
    assert u.CloseClipboard()

text = "D:\\new\\árvíz 🎉\r\n" * 5000
put(UNICODE, (text + "\0").encode("utf-16-le"))
assert read_clipboard_text() == text
put(DIB, b"\x28" + b"\0" * 43)
assert read_clipboard_text() == "", "an image is not text"
put(UNICODE, b"")
assert read_clipboard_text() == "", "empty"

put(UNICODE, "held\0".encode("utf-16-le"))
with subprocess.Popen([sys.executable, "-c", sys.argv[1]], stdin=-1, stdout=-1, text=True) as other:
    assert other.stdout.readline() == "held\n"
    assert read_clipboard_text() == "", "gave up on a clipboard that stays held"
    def released_during_the_wait(_seconds):
        other.stdin.write("release\n"); other.stdin.flush()
        assert other.stdout.readline() == "released\n"
    hermes_cli.clipboard.time = types.SimpleNamespace(sleep=released_during_the_wait)
    assert read_clipboard_text() == "held", "waited for a clipboard that is released a moment later"
print("ok")
"""


@pytest.mark.platforms("windows")
def test_windows_reader_returns_text_and_survives_an_image_an_empty_or_a_held_clipboard(monkeypatch):
    for name in ("SSH_CONNECTION", "SSH_TTY", "SSH_CLIENT"):
        monkeypatch.delenv(name, raising=False)
    done = subprocess.run([sys.executable, "-X", "utf8", "-c", _READ, _HOLD], capture_output=True, text=True,
                          encoding="utf-8", timeout=60, check=False)
    assert done.stdout.strip() == "ok", done.stderr
