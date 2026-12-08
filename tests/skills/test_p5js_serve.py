"""The p5js skill's dev server stays on loopback (regression for #160824)."""

import contextlib
import os
import shutil
import signal
import socket
import subprocess
import urllib.request
from pathlib import Path

import pytest

from tests.waiting import wait_until

SCRIPT = Path(__file__).resolve().parents[2] / "skills" / "creative" / "p5js" / "scripts" / "serve.sh"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _accepts(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=1).close()
    except OSError:
        return False
    return True


# Linux routes all of 127.0.0.0/8 to lo, so 127.0.0.2 stands in for a non-loopback-bound
# interface: a server on 0.0.0.0 (or a dual-stack ::) accepts it, one on 127.0.0.1 does not.
@pytest.mark.platforms("linux")
@pytest.mark.skipif(shutil.which("python3") is None, reason="serve.sh needs python3")
def test_serve_sh_listens_on_loopback_only(tmp_path):
    (tmp_path / "asset.txt").write_text("served")
    port = _free_port()
    proc = subprocess.Popen(
        ["bash", str(SCRIPT), str(port), str(tmp_path)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        wait_until(lambda: _accepts("127.0.0.1", port), timeout=15, what="serve.sh to listen")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/asset.txt", timeout=5) as resp:
            assert resp.read() == b"served"
        assert not _accepts("127.0.0.2", port)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
