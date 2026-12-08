"""Skill-shipped dev servers stay on loopback (regression for #160824)."""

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

REPO = Path(__file__).resolve().parents[2]


def _p5js(root: Path, port: int) -> list[str]:
    return ["bash", str(REPO / "skills/creative/p5js/scripts/serve.sh"), str(port), str(root)]


def _scrollcraft(root: Path, port: int) -> list[str]:
    script = REPO / "optional-skills/web-development/scrollcraft/scripts/serve.mjs"
    return ["node", str(script), "--root", str(root), "--port", str(port)]


def _gitnexus_proxy(root: Path, port: int) -> list[str]:
    return ["node", str(REPO / "optional-skills/research/gitnexus-explorer/scripts/proxy.mjs"), str(root), str(port)]


SERVERS = [
    pytest.param(_p5js, "python3", id="p5js-serve.sh"),
    pytest.param(_scrollcraft, "node", id="scrollcraft-serve.mjs"),
    pytest.param(_gitnexus_proxy, "node", id="gitnexus-proxy.mjs"),
]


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
@pytest.mark.parametrize(("command", "runtime"), SERVERS)
def test_dev_server_listens_on_loopback_only(tmp_path, command, runtime):
    if shutil.which(runtime) is None:
        pytest.skip(f"needs {runtime}")
    (tmp_path / "asset.txt").write_text("served")
    port = _free_port()
    proc = subprocess.Popen(
        command(tmp_path, port),
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        wait_until(lambda: _accepts("127.0.0.1", port), timeout=15, what="the server to listen")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/asset.txt", timeout=5) as resp:
            assert resp.read() == b"served"
        assert not _accepts("127.0.0.2", port)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
