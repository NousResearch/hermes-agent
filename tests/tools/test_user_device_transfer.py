"""Connector file transfers on the user's computer: the existing device.authorize + device.exec, one fixed helper."""
import base64
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading

import pytest

from tests.waiting import wait_until
from tools.user_device.binding import bind_turn_route, unbind_turn_route
from tools.user_device.routes import DeviceRequestError, GrantBook, forget_route
from tools.user_device.transfer import (
    ANSWER_MAX_BYTES, DeviceTransferError, ScanResult, decode_transfer_answer, device_transfer, device_transfers_available,
    encode_transfer_answer)

_HELPER = """
import json, os, sys
sys.path.insert(0, os.environ["HERMES_REPO"])
from tools.user_device.transfer import ScanResult, encode_transfer_answer, parse_transfer_request
request = parse_transfer_request(json.load(sys.stdin))
with open(os.environ["HELPER_LOG"], "a") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(), "request": request.model_dump()}) + "\\n")
print("a warning on stderr", file=sys.stderr)
print(encode_transfer_answer(ScanResult(files=[{"path": "a.txt", "size": 2, "sha256": "0" * 64,
                                                "mimetype": "text/plain"}], skipped=[".env"])))
"""
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _App:
    """The Desktop end of one session's route: mints grants like Electron's authority, and runs each
    device.exec with bash in its cwd like Electron's executor (``cd -- <cwd> || exit 126``)."""

    def __init__(self, tmp_path, *, denial=None, helper=True):
        self.work = tmp_path / "work"
        (self.work / "docs").mkdir(parents=True)
        self.bin = tmp_path / "bin"
        self.bin.mkdir()
        self.log = tmp_path / "helper.log"
        if helper:
            (tmp_path / "helper.py").write_text(_HELPER)
            hermes = self.bin / "hermes"
            hermes.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -I {shlex.quote(str(tmp_path / 'helper.py'))} \"$@\"\n")
            hermes.chmod(0o755)
        self.descriptor = {"device_id": "dev-transfer-1", "os": "linux", "home": str(tmp_path), "cwd": str(self.work),
                           "temp_dir": str(tmp_path), "shell_available": True}
        self.grants, self.withdrawn, self.live = GrantBook(), False, True
        self.denial, self.hang, self.minted, self.calls = denial, None, set(), []

    def connected(self):
        return self.live and not self.withdrawn

    def request(self, method, params, *, timeout, cancelled=lambda: False):
        self.calls.append((method, dict(params)))
        if method == "device.authorize":
            if self.denial is not None:
                return self.denial
            grant = f"grant-{len(self.calls)}"
            self.minted.add(grant)
            return {"grant": grant, "scope": "once"}
        if method in ("device.release", "device.cancel"):
            self.minted.discard(params.get("grant"))
            return {"released": True} if method == "device.release" else {"cancelled": True}
        assert method == "device.exec"
        if params["grant"] not in self.minted:
            raise DeviceRequestError(4403, "The grant has expired.")
        if self.hang is not None:
            self.hang.set()
            wait_until(cancelled, timeout=10, what="the transfer to see the stop")
            raise DeviceRequestError(0, "the Hermes Desktop app did not answer")
        script = f"cd -- {shlex.quote(params['cwd'])} || exit 126\n{params['command']}"
        env = {"PATH": str(self.bin), "HELPER_LOG": str(self.log), "HERMES_REPO": _REPO}
        ran = subprocess.run([shutil.which("bash") or "bash", "-c", script], input=params["stdin"], capture_output=True, text=True, env=env,
                             timeout=60, check=False)
        return {"output": ran.stdout + ran.stderr, "exit_code": ran.returncode}

    def execs(self):
        return [params for method, params in self.calls if method == "device.exec"]


@pytest.fixture
def bound(tmp_path):
    routes = []

    def bind(**kwargs):
        app = _App(tmp_path, **kwargs)
        routes.append((bind_turn_route("transfer-task", app), app))
        return app
    yield bind
    for token, app in routes:
        unbind_turn_route(token)
        forget_route(app)


@pytest.mark.platforms("posix")  # real bash children, like the app's executor
def test_an_approved_transfer_runs_only_the_fixed_helper_in_the_task_cwd(bound):
    """The helper runs as the one fixed command, in the device task's cwd, with the path resolved there; a path
    the user did not approve never reaches the app; the call's once-grant is released when the block ends."""
    app = bound()
    assert device_transfers_available("transfer-task")
    with device_transfer("transfer-task", "gmail_send_email", ["docs"]) as transfer:
        answer = transfer({"operation": "scan", "path": "docs", "mode": "directory"})
        with pytest.raises(DeviceTransferError) as refused:
            transfer({"operation": "scan", "path": "../secrets", "mode": "directory"})
    assert answer == {"files": [{"path": "a.txt", "size": 2, "sha256": "0" * 64, "mimetype": "text/plain"}],
                      "skipped": [".env"]}
    assert refused.value.reason == "TRANSFER_NOT_APPROVED"
    seen = [json.loads(line) for line in app.log.read_text().splitlines()]
    assert seen == [{"argv": ["connector-transfer"], "cwd": str(app.work),
                     "request": {"operation": "scan", "path": str(app.work / "docs"), "mode": "directory"}}]
    assert [p["command"] for p in app.execs()] == ["hermes connector-transfer"]
    assert [m for m, _ in app.calls] == ["device.authorize", "device.exec", "device.release"]
    assert str(app.work / "docs") in app.calls[0][1]["detail"]


@pytest.mark.platforms("posix")
def test_expired_approval_requires_a_new_grant_for_the_same_paths(bound):
    app = bound()
    with device_transfer("transfer-task", "send", ["docs"]) as transfer:
        app.minted.clear()
        transfer({"operation": "scan", "path": "docs", "mode": "directory"})
    cards = [p["detail"] for method, p in app.calls if method == "device.authorize"]
    assert len(cards) == 2 and cards[0] == cards[1]
    assert not app.minted and len(app.log.read_text().splitlines()) == 1


def test_nothing_reaches_the_computer_when_declined_turned_off_or_disconnected(bound):
    """Declined: refused after the card, no exec. Turned off or disconnected: not advertised, refused before any
    request. No device at all: refused, never this machine."""
    assert not device_transfers_available("transfer-task")
    with pytest.raises(DeviceRequestError):
        with device_transfer("transfer-task", "gmail_send_email", ["docs"]):
            pass
    app = bound(denial={"denied": True})
    with pytest.raises(DeviceRequestError) as declined:
        with device_transfer("transfer-task", "gmail_send_email", ["docs"]):
            pass
    assert declined.value.code == 4403 and "declined" in declined.value.message
    app.denial = {"denied": True, "reason": "off"}
    with pytest.raises(DeviceRequestError) as disabled:
        with device_transfer("transfer-task", "gmail_send_email", ["docs"]):
            pass
    assert disabled.value.code == 4403
    assert "Do not retry" in disabled.value.message
    sent = len(app.calls)
    for withdrawn, live, code, cause in (
        (True, True, 4403, "turned off"),
        (False, False, 0, "not connected"),
    ):
        app.withdrawn, app.live = withdrawn, live
        assert not device_transfers_available("transfer-task")
        with pytest.raises(DeviceRequestError) as refused:
            with device_transfer("transfer-task", "gmail_send_email", ["docs"]):
                pass
        assert refused.value.code == code
        assert cause in refused.value.message
        assert "Hermes Desktop" not in refused.value.message
        assert len(app.calls) == sent
        if withdrawn:
            assert refused.value.message == disabled.value.message
    assert not app.execs()


@pytest.mark.platforms("posix")  # real bash children, like the app's executor
def test_a_missing_helper_refuses_gracefully_and_a_cancel_stops_the_exec(bound, tmp_path):
    """A computer without the helper answers HELPER_UNAVAILABLE (not a crash, no retry elsewhere); an interrupt
    mid-transfer cancels that very exec on the app and raises."""
    app = bound(helper=False)
    with device_transfer("transfer-task", "gmail_send_email", ["docs"]) as transfer:
        with pytest.raises(DeviceTransferError) as missing:
            transfer({"operation": "scan", "path": "docs", "mode": "directory"})
    assert missing.value.reason == "HELPER_UNAVAILABLE"
    app.hang = stop = threading.Event()
    with device_transfer("transfer-task", "gmail_send_email", ["docs"], cancelled=stop.is_set) as transfer:
        with pytest.raises(DeviceRequestError) as cancelled:
            transfer({"operation": "upload", "path": "docs", "mode": "directory", "uploads": []})
    assert cancelled.value.code == 0
    cancels = [params for method, params in app.calls if method == "device.cancel"]
    assert [c["exec_id"] for c in cancels] == [app.execs()[-1]["exec_id"]]


def test_a_5000_entry_scan_answer_fits_the_apps_output_cap_or_fails_clearly():
    """The app relays only the last 1 MiB of output: a full 5000-entry scan round-trips through the compressed
    answer line under the cap; an answer that cannot fit becomes a clear TRANSFER_ANSWER_TOO_LARGE error."""
    entries = [{"path": f"src/module_{i // 50}/component_{i}.tsx", "size": 1000 + i,
                "sha256": hashlib.sha256(str(i).encode()).hexdigest(), "mimetype": "text/plain"} for i in range(5000)]
    line = encode_transfer_answer(ScanResult(files=entries))
    assert len(line) <= ANSWER_MAX_BYTES < 1024 * 1024
    assert decode_transfer_answer("noise on stderr\n" + line + "\n")["files"] == entries
    huge = [{**entry, "path": "".join(hashlib.sha512(f"{entry['sha256']}{k}".encode()).hexdigest() for k in range(4))}
            for entry in entries]
    error = decode_transfer_answer(encode_transfer_answer(ScanResult(files=huge)))["error"]
    assert error["code"] == "TRANSFER_ANSWER_TOO_LARGE"
    assert "smaller folder" in error["message"] and "Hermes Desktop" not in error["message"]

def test_transfer_answer_requires_exactly_one_complete_gzip_member():
    line = encode_transfer_answer({"ok": True})
    ((key, value),) = json.loads(line).items()
    packed = base64.b64decode(value)
    for broken in (packed[:-8], packed[:-1], packed + b"junk", packed + packed):
        answer = json.dumps({key: base64.b64encode(broken).decode("ascii")})
        assert decode_transfer_answer(line + "\n" + answer) is None
