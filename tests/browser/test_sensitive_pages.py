"""Sensitive-page shield contract: a protected page's view never leaves the browser tool, input is not sent
to one, and a handback makes only the approved page readable."""

from __future__ import annotations

import contextlib
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from browser import sensitive_pages as sp
from browser.session_lifecycle import cleanup_browser, cleanup_single_session
from tests.waiting import wait_until

LOGIN = sp.SensitiveFrame(url="http://shop.test/login", kinds=("sign-in",))
CARD = sp.SensitiveFrame(url="http://pay.test/card", kinds=("payment",))
OTP = sp.SensitiveFrame(url="http://shop.test/otp", kinds=("one-time-code",))
WS = "ws://127.0.0.1:1"


class _Watch:
    """Stands in for the CDP connection: each ``check`` returns the next scripted verdict."""
    verdicts: list[sp.ShieldVerdict] = []

    def __init__(self, _ws_url: str) -> None:
        pass

    def start(self) -> None:
        pass

    def check(self) -> sp.ShieldVerdict:
        return _Watch.verdicts.pop(0)

    def reset_seen(self) -> None:
        pass

    def stop(self) -> None:
        pass


@pytest.fixture
def shield(monkeypatch):
    answers: list[str] = []
    monkeypatch.setattr(sp, "ShieldWatch", _Watch)
    monkeypatch.setattr(sp, "_resolve_ws", lambda url: url)
    monkeypatch.setattr("approval.prompt.request_elicitation_consent", lambda *a, **kw: answers.pop(0))
    sp.forget_task("t")
    yield answers
    sp.forget_task("t")


def _exec(tmp_path, verdicts, stdout="SECRET-ON-PAGE", *, ws=WS, raises=None):
    """One guarded browser_exec dispatch whose run writes a screenshot and a workspace file."""
    _Watch.verdicts = list(verdicts)
    ran = []
    shots, workspace = tmp_path / "shots", tmp_path / "ws"
    shots.mkdir(exist_ok=True)
    workspace.mkdir(exist_ok=True)

    log = tmp_path / "shots.log"

    def run():
        ran.append(True)
        _shoot(log, shots / "shot.png")
        (workspace / "page.txt").write_text(stdout)
        if raises is not None:
            raise raises
        return {"proc": subprocess.CompletedProcess([], 0, stdout, "")}

    result = sp.guard_exec({"BU_CDP_URL": ws}, "t", time.time(), run,
                           discard_roots=[str(workspace)], shots_log=str(log))
    return result, ran, shots, workspace


def _shoot(log, path):
    """What the call's own capture_screenshot does: log the path and its bytes' digest, then write it."""
    import hashlib
    with open(log, "a") as f:
        f.write(json.dumps({"path": str(path), "tmp": str(path.parent / ".shot-x.tmp"),
                            "sha256": hashlib.sha256(b"png").hexdigest()}) + "\n")
    path.write_bytes(b"png")


def test_withheld_view_leaves_nothing_and_handback_unlocks_only_that_page(tmp_path, shield):
    # A sign-in page appears during the call; the user declines the handback: nothing of it survives.
    shield.append("decline")
    result, ran, shots, workspace = _exec(tmp_path, [sp.ShieldVerdict(), sp.ShieldVerdict(sensitive=[LOGIN])])
    assert ran and result["code"] == "sensitive_page_withheld"
    assert "SECRET-ON-PAGE" not in str(result)
    assert not (shots / "shot.png").exists() and not (workspace / "page.txt").exists()

    # Next call: the user hands the sign-in page back, so the call runs and its output is returned.
    shield.append("accept")
    result, ran, _, _ = _exec(tmp_path, [sp.ShieldVerdict(sensitive=[LOGIN])] * 3)
    assert ran and "SECRET-ON-PAGE" in result["proc"].stdout

    # Closing the task's browser ends the handback: the same sign-in page is withheld again.
    cleanup_browser("t")
    assert sp._approved("t", WS) == set()
    sp.hand_back("t", WS, [LOGIN])

    # A different protected page (a payment frame) is still withheld: the handback named only the login.
    shield.append("decline")
    result, _, _, _ = _exec(tmp_path, [sp.ShieldVerdict(sensitive=[LOGIN]),
                                       sp.ShieldVerdict(sensitive=[LOGIN, CARD])])
    assert result["code"] == "sensitive_page_withheld" and "pay.test/card" in result["error"]
    assert "SECRET-ON-PAGE" not in str(result)


@pytest.mark.parametrize("before", [sp.ShieldVerdict(sensitive=[CARD]), sp.ShieldVerdict(unverifiable="frame gone")])
def test_unapproved_or_unverifiable_page_is_never_driven(tmp_path, shield, before):
    shield.append("decline")
    result, ran, _, _ = _exec(tmp_path, [before])
    assert not ran, "the call ran against a protected (or unchecked) page"
    assert result["code"] == "sensitive_page_withheld"


def test_withheld_call_spares_files_it_did_not_write(tmp_path, shield):
    """Only what this call wrote goes: earlier files stay byte-identical, an appended batch file keeps its
    earlier content, and a screenshot another call saves into the shared temp dir meanwhile survives."""
    shots, workspace = tmp_path / "shots", tmp_path / "ws"
    shots.mkdir()
    workspace.mkdir()
    (workspace / "notes.txt").write_text("earlier notes")
    (workspace / "batches.json").write_text('[{"batch": 1}]')
    (shots / "other-task.png").write_bytes(b"earlier screenshot")
    (shots / "daemon.pid").write_text("123")
    _Watch.verdicts = [sp.ShieldVerdict(), sp.ShieldVerdict(sensitive=[LOGIN])]
    shield.append("decline")

    log = tmp_path / "shots.log"

    def run():
        _shoot(log, shots / "shot.png")
        _shoot(tmp_path / "other-call.log", shots / "concurrent-other-task.png")  # another call, same dir
        with open(workspace / "batches.json", "a") as f:
            f.write("SECRET-ON-PAGE")
        return {"proc": subprocess.CompletedProcess([], 0, "SECRET-ON-PAGE", "")}

    result = sp.guard_exec({"BU_CDP_URL": WS}, "t", time.time(), run,
                           discard_roots=[str(workspace)], shots_log=str(log))
    assert result["code"] == "sensitive_page_withheld"
    assert (workspace / "notes.txt").read_text() == "earlier notes"
    assert (workspace / "batches.json").read_text() == '[{"batch": 1}]'
    assert (shots / "other-task.png").read_bytes() == b"earlier screenshot"
    assert (shots / "daemon.pid").read_text() == "123"
    assert (shots / "concurrent-other-task.png").read_bytes() == b"png"
    assert not (shots / "shot.png").exists()


def test_withheld_call_removes_only_screenshot_bytes_it_wrote(tmp_path, shield, monkeypatch):
    """The real capture_screenshot: a capture that failed leaves the earlier shot.png untouched, and a
    screenshot another call wrote over this call's protected one afterwards survives the discard."""
    import base64
    from tools import browser_use_shot as bus

    shot, log = tmp_path / "shot.png", tmp_path / "shots.log"
    shot.write_bytes(b"earlier screenshot")
    monkeypatch.setenv(bus.SHOTS_LOG_ENV, str(log))
    replies: list = []

    def cdp(method, **_kw):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"data": base64.b64encode(reply).decode()}

    capture = bus.make_capture_screenshot(cdp, lambda: {"targetId": "T"})

    def withheld(run):
        _Watch.verdicts = [sp.ShieldVerdict(), sp.ShieldVerdict(sensitive=[LOGIN])]
        shield.append("decline")
        result = sp.guard_exec({"BU_CDP_URL": WS}, "t", time.time(), run, discard_roots=[], shots_log=str(log))
        assert result["code"] == "sensitive_page_withheld"
        log.unlink(missing_ok=True)

    def failed_capture():
        replies.extend([TimeoutError(), TimeoutError()])
        with pytest.raises(RuntimeError):
            capture(str(shot))
        raise subprocess.TimeoutExpired("cli", 1)

    withheld(failed_capture)
    assert shot.read_bytes() == b"earlier screenshot"

    def overwritten_by_another_call():
        replies.append(b"PROTECTED")
        capture(str(shot))
        assert shot.read_bytes() == b"PROTECTED"
        shot.write_bytes(b"another call's screenshot")
        return {"proc": subprocess.CompletedProcess([], 0, str(shot), "")}

    withheld(overwritten_by_another_call)
    assert shot.read_bytes() == b"another call's screenshot"

    def kept():
        replies.append(b"PROTECTED")
        capture(str(shot))
        return {"proc": subprocess.CompletedProcess([], 0, "", "")}

    withheld(kept)
    assert not shot.exists() and not list(tmp_path.glob(".shot-*"))


@pytest.mark.platforms("posix")
def test_workspace_named_pipe_never_stalls_a_call(tmp_path):
    """A named pipe (or a link to one) in the workspace is skipped, never opened: opening it would block
    before the call even starts, beyond the reach of its timeout."""
    # Its own directory: tmp_path also holds the sandbox Hermes home, where the child's first config read
    # seeds SOUL.md (seen on macOS), and that file is no part of this workspace.
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("notes")
    os.mkfifo(workspace / "pipe")
    os.symlink(workspace / "pipe", workspace / "pipe-link")
    code = ("import sys; from browser.sensitive_pages import snapshot_outputs, _discard_outputs;"
            "s = snapshot_outputs([sys.argv[1]]); print(sorted(s));"
            "print(_discard_outputs('', 0.0, {}, [sys.argv[1]], []))")
    proc = subprocess.run([sys.executable, "-c", code, str(workspace)], capture_output=True, text=True, check=False,
                          encoding="utf-8", timeout=30, cwd=os.path.dirname(os.path.dirname(sp.__file__)))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[0] == repr([str(workspace / "notes.txt")])
    assert (workspace / "pipe").exists() and os.path.islink(workspace / "pipe-link")


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any file")
def test_withheld_call_keeps_a_file_it_could_not_read_before(tmp_path, shield):
    """A workspace file the shield cannot read is still an earlier file: a withheld call never deletes it."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    locked = workspace / "locked.txt"
    locked.write_text("earlier, unreadable")
    locked.chmod(0)
    try:
        _Watch.verdicts = [sp.ShieldVerdict(), sp.ShieldVerdict(sensitive=[LOGIN])]
        shield.append("decline")
        result = sp.guard_exec({"BU_CDP_URL": WS}, "t", time.time(),
                               lambda: {"proc": subprocess.CompletedProcess([], 0, "", "")},
                               discard_roots=[str(workspace)], shots_log=str(tmp_path / "shots.log"))
        assert result["code"] == "sensitive_page_withheld"
        assert locked.exists() and "locked.txt" not in result.get("discarded_files", [])
    finally:
        locked.chmod(0o600)
    assert locked.read_text() == "earlier, unreadable"


def test_call_without_a_screenshot_log_never_runs(tmp_path, shield):
    """No per-call screenshot log means a protected screenshot could not be withheld: refuse up front."""
    _Watch.verdicts = [sp.ShieldVerdict(), sp.ShieldVerdict()]
    ran = []
    result = sp.guard_exec({"BU_CDP_URL": WS}, "t", time.time(),
                           lambda: ran.append(1) or {"proc": subprocess.CompletedProcess([], 0, "", "")},
                           discard_roots=[str(tmp_path)], shots_log=None)
    assert not ran and result["code"] == "sensitive_page_withheld"


@pytest.mark.parametrize(("saved", "enabled"), [(None, False), ("off", False), ("shield", True), ("Shield ", True)])
def test_shield_switch_is_read_from_the_saved_config(saved, enabled):
    """browser.sensitive_pages as the browser tool reads it: from the profile's config.yaml, off by default."""
    from hermes_constants import get_hermes_home
    config = get_hermes_home() / "config.yaml"
    config.write_text("model: {}\n" if saved is None else f"browser:\n  sensitive_pages: '{saved}'\n",
                      encoding="utf-8")
    assert sp.shield_enabled() is enabled


def test_timed_out_call_on_protected_page_leaves_nothing(tmp_path, shield):
    shield.append("decline")
    result, ran, shots, workspace = _exec(tmp_path, [sp.ShieldVerdict(), sp.ShieldVerdict(sensitive=[LOGIN])],
                                          raises=subprocess.TimeoutExpired("cli", 1))
    assert ran and result["code"] == "sensitive_page_withheld"
    assert not (shots / "shot.png").exists() and not (workspace / "page.txt").exists()
    # An ordinary page keeps the timeout behaviour: the error surfaces and the files written so far stay.
    with pytest.raises(subprocess.TimeoutExpired):
        _exec(tmp_path, [sp.ShieldVerdict(), sp.ShieldVerdict()], raises=subprocess.TimeoutExpired("cli", 1))
    assert (workspace / "page.txt").exists()


def test_handback_rechecks_before_running(tmp_path, shield):
    # The user handed back the login page but has since moved to a one-time-code page: ask again, never run.
    shield.extend(["accept", "decline"])
    result, ran, _, _ = _exec(tmp_path, [sp.ShieldVerdict(sensitive=[LOGIN]), sp.ShieldVerdict(sensitive=[OTP])])
    assert not ran and result["code"] == "sensitive_page_withheld" and "shop.test/otp" in result["error"]


def test_handback_belongs_to_the_browser_it_was_given_in(tmp_path, shield):
    sp.hand_back("t", WS, [LOGIN])
    # A replacement browser (new endpoint) asks again for the same page.
    shield.append("decline")
    result, ran, _, _ = _exec(tmp_path, [sp.ShieldVerdict(sensitive=[LOGIN])], ws="ws://127.0.0.1:2")
    assert not ran and result["code"] == "sensitive_page_withheld"
    # Any session teardown (idle cleaner, replacement, /browser connect) ends the task's handbacks.
    cleanup_single_session("t")
    assert sp._approved("t", WS) == set()


def test_failed_watcher_setup_is_unverifiable():
    import asyncio

    watch = sp.ShieldWatch.__new__(sp.ShieldWatch)
    watch._sessions, watch._setup_tasks, watch._unwatched = {}, [], set()

    async def cdp(method, params=None, session_id=None):
        if method == "Target.getTargets":
            return {"targetInfos": [{"type": "page", "targetId": "T1"}]}
        if method == "Target.attachToTarget":
            return {"sessionId": "S1"}
        if method == "Runtime.addBinding":
            raise RuntimeError("binding refused")
        if method == "Page.getFrameTree":
            return {"frameTree": {"frame": {"id": "T1", "url": "http://shop.test/"}}}
        if method == "Page.createIsolatedWorld":
            return {"executionContextId": 1}
        return {"result": {"value": {"kinds": [], "url": "http://shop.test/"}}}

    watch._cdp = cdp
    verdict = asyncio.run(watch._check_all())
    assert verdict.unverifiable, "a frame Hermes could not watch was trusted"


def _chrome() -> str:
    found = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome")))
    return found[-1] if found else (shutil.which("chromium") or shutil.which("google-chrome") or "")


@contextlib.contextmanager
def _live_page(tmp_path, page):
    """A headless Chromium on a loopback port showing ``page``: yields (browser ws, page ws)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([_chrome(), "--headless=new", "--no-sandbox", f"--remote-debugging-port={port}",
                             f"--user-data-dir={tmp_path / 'profile'}", "--no-first-run", page],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def browser_ws() -> str:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1) as r:
                return json.load(r)["webSocketDebuggerUrl"]
        except OSError:
            return ""

    def page_ws() -> str:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                return next((t["webSocketDebuggerUrl"] for t in json.load(r)
                             if t["type"] == "page" and t["url"].startswith("data:")), "")
        except OSError:
            return ""

    try:
        yield wait_until(browser_ws, timeout=10), wait_until(page_ws, timeout=10)
    finally:
        proc.kill()
        proc.wait(timeout=5)


def _page_eval(page_ws: str, expression: str) -> None:
    from websockets.sync.client import connect
    with connect(page_ws, proxy=None) as ws:
        ws.send(json.dumps({"id": 1, "method": "Runtime.evaluate",
                            "params": {"awaitPromise": True, "expression": expression}}))
        ws.recv(timeout=5)


@pytest.mark.skipif(not _chrome(), reason="needs a local Chromium")
@pytest.mark.parametrize("root", [
    "document.getElementById('host').shadowRoot",  # a shadow root the page already had
    "document.getElementById('late').attachShadow({mode: 'open'})",  # attached now to an existing element
])
def test_watcher_sees_a_form_that_flashes_inside_a_shadow_root(tmp_path, root):
    """Real Chromium: a password field shown in a shadow root and removed well inside one poll interval,
    before the final check, is still reported."""
    page = ("data:text/html,<body><div id=host></div><div id=late></div><script>"
            "document.getElementById('host').attachShadow({mode:'open'}).innerHTML='<p>hi</p>'</script></body>")
    with _live_page(tmp_path, page) as (browser_ws, page_ws):
        watch = sp.ShieldWatch(browser_ws)
        watch.start()
        try:
            # Resolves once the field is gone again, so the final check sees an ordinary page.
            _page_eval(page_ws, f"new Promise((done) => {{ const r = {root};"
                                " const i = document.createElement('input'); i.type = 'password'; r.appendChild(i);"
                                " requestAnimationFrame(() => setTimeout(() => { i.remove(); done(1); }, 10)); })")
            verdict = watch.check()
        finally:
            watch.stop()
    assert not verdict.unverifiable, verdict.unverifiable
    assert any("sign-in" in f.kinds for f in verdict.sensitive), verdict


@pytest.mark.skipif(not _chrome(), reason="needs a local Chromium")
def test_finished_call_leaves_no_watcher_running_in_the_page(tmp_path):
    """Real Chromium: once a call's watch ends, its in-page timer, observer and listener are gone, so a page
    that stays open is not scanned by every earlier call's watcher. The connection stays open here so a
    still-running watcher would be heard."""
    page = "data:text/html,<body><div id=host></div></body>"
    with _live_page(tmp_path, page) as (browser_ws, page_ws):
        watch = sp.ShieldWatch(browser_ws)
        watch.start()
        try:
            watch._call(watch._stop_page_watchers(), timeout=10)
            _page_eval(page_ws, "new Promise((done) => { const i = document.createElement('input');"
                                " i.type = 'password'; document.body.appendChild(i);"
                                " document.getElementById('host').attachShadow({mode: 'open'});"
                                " setTimeout(() => { i.remove(); done(1); }, 1000); })")
            seen = dict(watch._seen)
        finally:
            watch.stop()
    assert seen == {}, f"a stopped watcher still reported {seen}"
