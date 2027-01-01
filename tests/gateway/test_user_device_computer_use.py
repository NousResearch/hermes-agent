"""computer_use with device="user": the REAL cua-driver on this machine stands in for the user's computer.

The fake Desktop connection (``test_user_device_bridge._DesktopDevice``) runs every ``device.exec`` with
bash, on a private X display (Xvnc) holding one xmessage window, so the driver's daemon, its CLI and the
screenshot file all live "on the user's computer" and reach the agent only through device.exec.
"""
import asyncio
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

from tests.gateway import test_user_device_bridge as bridge_tests
from tests.gateway.test_user_device_bridge import _DesktopDevice, _call, _close, _descriptor, _turn
from tests.waiting import wait_until

pytestmark = pytest.mark.skipif(not (shutil.which("cua-driver") and shutil.which("Xvnc") and shutil.which("xmessage")),
                                reason="needs cua-driver, Xvnc and xmessage on this machine")

device_chat = bridge_tests.device_chat  # the live-chat fixture, shared


@pytest.fixture
def screen(tmp_path):
    """A private X display with one window; every process is ours, killed by pid."""
    display = f":{90 + os.getpid() % 300}"
    xvnc = subprocess.Popen(["Xvnc", display, "-SecurityTypes", "None", "-geometry", "1024x768", "-depth", "24",
                             "-localhost", "-rfbport", "0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    env = {**os.environ, "DISPLAY": display}
    env.pop("WAYLAND_DISPLAY", None)
    window = None
    try:
        wait_until(lambda: subprocess.run(["xdpyinfo"], env=env, capture_output=True, check=False).returncode == 0
                   if shutil.which("xdpyinfo") else os.path.exists(f"/tmp/.X11-unix/X{display[1:]}"),  # no-tmp: ok — the X server's socket dir
                   timeout=15, what="Xvnc ready")
        window = subprocess.Popen(["xmessage", "-geometry", "400x200+40+40", "-buttons", "okay", "hello device"],
                                  env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.5)  # health: allow HX013 -- the window maps asynchronously after the client connects
        yield env
    finally:
        for proc in (window, xvnc):
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                proc.wait(10)


def _release(chat):
    """Release the session's computer_use backends the way its owner does (in the profile's scope): the
    driver's daemon on the user's computer is stopped through device.exec while the app is still there."""
    from gateway.session_authorities import owner_scope
    from tools.computer_use.tool import release_computer_use_session
    with owner_scope(chat.authority):
        release_computer_use_session("")


@pytest.mark.platforms("linux")  # Xvnc + cua-driver
@pytest.mark.asyncio
async def test_computer_use_capture_and_click_run_on_the_users_computer(device_chat, screen, tmp_path):
    """capture(device="user") returns the user's screen as an image through device.exec (the screenshot file is
    read back over the exec channel); a click then lands on it in the same driver session."""
    from gateway import user_device_bridge
    client = _DesktopDevice(asyncio.get_running_loop(), scope="session", env=screen)
    chat = await device_chat(client)
    descriptor = {**_descriptor(tmp_path, chat.work), "computer_use": True}
    from tui_gateway.connection_capabilities import apply_client_capabilities
    apply_client_capabilities(client, {"device": descriptor})
    token = user_device_bridge.bind_turn(_turn(chat))
    from approval.gate import disable_session_yolo, enable_session_yolo
    enable_session_yolo(f"agent:main:local:{chat.session_id}")  # the click's Hermes approval: nobody here to answer
    try:
        cap = await asyncio.to_thread(_call, chat, "computer_use", {"action": "capture", "mode": "som",
                                                                      "app": "Xmessage", "device": "user"})
        text = json.dumps(cap)
        assert "error" not in cap or not cap.get("error"), text[:2000]
        execs = [r["params"]["command"] for r in client.requests("device.exec")]
        assert any("cua-driver" in c and " serve " in c for c in execs)
        assert any("get_window_state" in c and "screenshot_out_file" in c for c in execs)
        assert any("base64" in c for c in execs)  # the screenshot came back over the exec channel

        clicked = await asyncio.to_thread(_call, chat, "computer_use", {"action": "click", "coordinate": [60, 60],
                                                                          "device": "user"})
        assert clicked.get("ok", True) is not False, clicked
        assert any("call click" in r["params"]["command"] for r in client.requests("device.exec"))
        assert {r["params"]["tool"] for r in client.requests("device.authorize")} == {"computer_use"}
        shot = cap.get("screenshot_path")
        assert shot and os.path.getsize(shot) > 1000, cap  # the user's screen, fetched back as a PNG
        assert Path(shot).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        # The daemon dies under us: that call fails (its outcome is unknown, so it is not replayed) and the next
        # one starts a fresh daemon instead of reusing the dead socket.
        import re
        sock = re.search(r"--socket '?([^' ]+\.sock)", " ".join(r["params"]["command"] for r in
                                                              client.requests("device.exec"))).group(1)
        await asyncio.to_thread(subprocess.run, ["cua-driver", "stop", "--socket", sock], env=screen,
                                capture_output=True, check=False)
        serves = sum(" serve " in r["params"]["command"] for r in client.requests("device.exec"))
        dead = await asyncio.to_thread(_call, chat, "computer_use", {"action": "capture", "mode": "vision",
                                                                       "app": "screen", "device": "user"})
        assert "error" in json.dumps(dead).lower(), dead
        again = await asyncio.to_thread(_call, chat, "computer_use", {"action": "capture", "mode": "vision",
                                                                        "app": "screen", "device": "user"})
        assert again.get("screenshot_path"), again
        assert sum(" serve " in r["params"]["command"] for r in client.requests("device.exec")) > serves
        await asyncio.to_thread(_release, chat)
        assert any("cua-driver stop --socket" in r["params"]["command"] for r in client.requests("device.exec"))
    finally:
        user_device_bridge.release_turn(token)
        disable_session_yolo(f"agent:main:local:{chat.session_id}")
        await _close(chat)
