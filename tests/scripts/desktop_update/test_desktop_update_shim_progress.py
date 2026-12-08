"""The shim's /progress contract, exercised against the real posix hand-off.

`ui.html` is one page for three operating systems, so the stage-and-elapsed
line it renders is only as good as the weakest orchestrator behind it. These
drive the real `posix.sh` and the real `serve-ui.py` -- no mocks, no source
reading -- because the posix half is the one that had no coverage.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SHIM_DIR = REPO_ROOT / "scripts" / "desktop-update"

# posix.sh re-execs itself through these to detach from Electron's process
# group; without them the hand-off never reaches its own main flow.
requires_posix_handoff = pytest.mark.skipif(
    not (os.path.exists("/bin/bash") and os.path.exists("/usr/bin/python3")),
    reason="posix.sh detaches through /bin/bash and /usr/bin/python3",
)


# ── serve-ui.py: what the page actually receives ───────────────────────────


@pytest.fixture
def progress(tmp_path):
    """The real loopback server, over a status file the test drives."""
    status = tmp_path / "hermes-update-status"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(SHIM_DIR / "serve-ui.py"),
            str(SHIM_DIR / "ui.html"),
            str(status),
            str(time.time()),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        port = int(proc.stdout.readline().strip())

        class Progress:
            def publish(self, state: str, message: str) -> None:
                status.write_text(json.dumps({"status": state, "message": message}))

            def corrupt(self) -> None:
                status.write_text("}not json{")

            def fetch(self, path: str, range_header: str | None = None):
                req = Request(f"http://127.0.0.1:{port}{path}")
                if range_header:
                    req.add_header("Range", range_header)
                try:
                    with urlopen(req, timeout=5) as r:
                        return r.status, dict(r.headers), r.read()
                except HTTPError as e:
                    return e.code, dict(e.headers), b""

            def poll(self) -> dict:
                with urlopen(f"http://127.0.0.1:{port}/progress", timeout=5) as r:
                    return json.loads(r.read())

        yield Progress()
    finally:
        proc.kill()
        proc.wait(timeout=5)


def test_elapsed_advances_between_publishes(progress):
    """The clock is stamped per request, not frozen at the last publish.

    Stages are minutes apart during a real update, so a value written into
    the status file would sit still through exactly the long waits this line
    exists to disprove.
    """
    progress.publish("running", "Updating code and dependencies")
    first = progress.poll()
    time.sleep(1.2)
    second = progress.poll()

    assert first["status"] == "running"
    assert second["message"] == first["message"] == "Updating code and dependencies"
    assert second["elapsed_seconds"] > first["elapsed_seconds"]


def test_every_state_carries_a_clock(progress):
    """Including the stage-less running state posix publishes at window open."""
    for state, message in [
        ("running", ""),
        ("running", "Installing the new app"),
        ("done", ""),
        ("manual", "Reopen Hermes to finish."),
        ("error", "Update failed."),
    ]:
        progress.publish(state, message)
        served = progress.poll()

        assert served["status"] == state
        assert served["message"] == message
        assert served["elapsed_seconds"] >= 0


def test_unreadable_status_still_serves_a_running_state(progress):
    """A window frozen on its last frame is the bug being fixed here."""
    progress.corrupt()
    served = progress.poll()

    assert served["status"] == "running"
    assert served["elapsed_seconds"] >= 0


# ── posix.sh: the stages it publishes at its own gates ─────────────────────

# Stands in for `hermes update`, and reports the stage that was on screen
# while it ran -- the update child is the only thing that can observe the
# window's state at the exact moment of the longest wait in the hand-off.
FAKE_HERMES = """#!/usr/bin/env bash
# The hand-off probes `update --help` for --keep-stash support before the
# real update call; answer it without consuming a counted call so the
# exits.N mapping below still refers to actual update attempts.
case "$*" in *--help*) echo "--keep-stash"; exit 0 ;; esac
n="$(cat "$HERMES_TEST_CALLS" 2>/dev/null || echo 0)"; n=$((n + 1))
printf '%s' "$n" > "$HERMES_TEST_CALLS"
for f in "$TMPDIR"/hermes-update-status.[0-9]*; do
  case "$f" in *.tmp) continue ;; esac
  cp "$f" "$HERMES_TEST_CAPTURE.$n" 2>/dev/null
done
exit "$(cat "$HERMES_TEST_EXITS.$n" 2>/dev/null || echo 0)"
"""


def _run_handoff(tmp_path, exits: dict[int, int]) -> list[dict]:
    """Run the real hand-off end to end; return the stage seen at each call."""
    install_root = tmp_path / "hermes-agent"
    (install_root / "venv" / "bin").mkdir(parents=True)
    hermes = install_root / "venv" / "bin" / "hermes"
    hermes.write_text(FAKE_HERMES)
    hermes.chmod(0o755)

    capture = tmp_path / "seen"
    calls = tmp_path / "calls"
    for call, code in exits.items():
        (tmp_path / f"exits.{call}").write_text(str(code))

    env = {
        **os.environ,
        "TMPDIR": str(tmp_path),
        "HERMES_TEST_CAPTURE": str(capture),
        "HERMES_TEST_CALLS": str(calls),
        "HERMES_TEST_EXITS": str(tmp_path / "exits"),
    }
    env.pop("HERMES_HOME", None)  # Exercise the legacy install-parent fallback.
    # The hand-off daemonizes and the launcher exits immediately; the result
    # file is the orchestrator's own completion signal.
    subprocess.run(
        [
            "/bin/bash",
            str(SHIM_DIR / "posix.sh"),
            "--install-root",
            str(install_root),
            "--no-ui",
        ],
        env=env,
        timeout=60,
        check=True,
    )

    result = tmp_path / ".hermes-update-result.json"
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline and not result.exists():
        time.sleep(0.1)
    assert result.exists(), "hand-off never wrote its result file"

    seen = sorted(tmp_path.glob("seen.*"), key=lambda p: int(p.suffix[1:]))

    return [json.loads(p.read_text()) for p in seen]


@requires_posix_handoff
def test_update_gate_publishes_its_stage_before_running(tmp_path):
    """`hermes update` is the longest wait in the hand-off and the one the
    Discord report sat through; the window must name it while it happens."""
    stages = _run_handoff(tmp_path, {1: 0})

    assert len(stages) == 1
    assert stages[0]["status"] == "running"
    assert stages[0]["message"] == "Updating code and dependencies"


@requires_posix_handoff
def test_retry_gate_publishes_a_distinct_stage(tmp_path):
    """A failed first attempt doubles the wait -- the second pass must not
    look like the first one hanging."""
    stages = _run_handoff(tmp_path, {1: 1, 2: 0})

    assert [s["message"] for s in stages] == [
        "Updating code and dependencies",
        "Retrying update",
    ]


# ── the optional plugin clip the page plays ────────────────────────────────


def _serve(html: Path, status: Path, media_dir: Path | None):
    args = [sys.executable, str(SHIM_DIR / "serve-ui.py"), str(html), str(status), str(time.time()), "0"]
    if media_dir is not None:
        args.append(str(media_dir))
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, text=True)
    return proc, int(proc.stdout.readline().strip())


def _get(port: int, path: str, range_header: str | None = None):
    req = Request(f"http://127.0.0.1:{port}{path}")
    if range_header:
        req.add_header("Range", range_header)
    try:
        with urlopen(req, timeout=5) as r:
            return r.status, dict(r.headers), r.read()
    except HTTPError as e:
        return e.code, dict(e.headers), b""


@pytest.fixture
def clip_dir(tmp_path):
    d = tmp_path / "plugins" / "update-video" / "updater-video"
    d.mkdir(parents=True)
    (d / "loop.webm").write_bytes(bytes(range(256)) * 3000)  # 768,000 bytes
    (d / "poster.jpg").write_bytes(b"\xff\xd8\xff" + b"\0" * 100)
    return d


def test_clip_is_served_in_ranges_a_looping_video_can_follow(tmp_path, clip_dir):
    """Chromium seeks a looping <video> back to 0 with Range requests."""
    size = (clip_dir / "loop.webm").stat().st_size
    proc, port = _serve(SHIM_DIR / "ui.html", tmp_path / "status", clip_dir)
    try:
        status, headers, body = _get(port, "/updating.webm", "bytes=0-")
        assert status == 206
        assert headers["Content-Type"] == "video/webm"
        assert headers["Content-Range"] == f"bytes 0-{len(body) - 1}/{size}"
        assert 0 < len(body) < size  # open-ended ranges come back in pieces

        status, _, tail = _get(port, "/updating.webm", f"bytes={size - 100}-")
        assert status == 206 and tail == (clip_dir / "loop.webm").read_bytes()[-100:]

        status, headers, whole = _get(port, "/updating.webm")
        assert status == 200 and len(whole) == size
        assert headers["Accept-Ranges"] == "bytes"

        status, headers, poster = _get(port, "/updating-poster.jpg")
        assert status == 200 and headers["Content-Type"] == "image/jpeg"
        assert _get(port, "/updating.mp4")[0] == 404  # not supplied
    finally:
        proc.kill()
        proc.wait(timeout=5)


def test_no_clip_directory_serves_no_media(progress):
    """Today's card: the page asks, the server has nothing, /progress is unaffected."""
    for path in ("/updating.webm", "/updating.mp4", "/updating-poster.jpg"):
        assert progress.fetch(path)[0] == 404
    progress.publish("running", "Installing")
    assert progress.poll()["status"] == "running"


def test_clip_swapped_for_a_symlink_after_discovery_is_refused(tmp_path, clip_dir):
    """posix.sh checked the file once; the server checks again on every read."""
    outside = tmp_path / "outside.webm"
    outside.write_bytes(b"\0" * 1000)
    proc, port = _serve(SHIM_DIR / "ui.html", tmp_path / "status", clip_dir)
    try:
        assert _get(port, "/updating.webm")[0] == 200
        (clip_dir / "loop.webm").unlink()
        (clip_dir / "loop.webm").symlink_to(outside)
        assert _get(port, "/updating.webm")[0] == 404
    finally:
        proc.kill()
        proc.wait(timeout=5)
