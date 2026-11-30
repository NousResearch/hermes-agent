"""The shared language server must outlive the client that performed ``initialize``.

Regression for the silent ``exit 1``: ``vscode-languageserver`` (pyright, and every Node
server built on it) reads ``params.processId`` from ``initialize`` and arms a 3 s
``setInterval`` that calls ``process.kill(processId, 0)``; the first tick after that pid is
gone runs ``process.exit(1)`` with no message.  The broker forwarded the *first client's*
``initialize`` — including its pid — to a server meant to serve later clients, so the server
died ~2.7 s after that one client exited and every other client was then respawned onto a
fresh process.

The fix rewrites ``processId`` to the broker's own pid (``_brokerized_init_params``), the
process that actually owns the server.  This test drives the real binary with two *separate*
python processes: A initializes and dies abruptly; 7 s later (>2 watchdog ticks) the same
pyright pid must still be alive and must answer B's hover.

Skipped when no ``pyright-langserver`` is installed.  The binary-free half of the contract
(the server is told the broker's pid, not the client's) lives in ``test_broker.py``.

Run the real-binary case by hand — the installed pyright sits under the real Hermes home,
which ``tests/home_io_guard.py`` forbids this process from stat'ing, so the path comes from
the environment instead of a probe:

    HERMES_LSP_E2E_PYRIGHT=$HOME/.hermes/lsp/bin/pyright-langserver \\
      bash scripts/run_tests.sh tests/agent/lsp/test_broker_client_exit_survives.py
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agent.lsp.broker import LSPBroker

pytestmark = pytest.mark.platforms("linux")

CHILD = str(Path(__file__).with_name("_shared_client_child.py"))
REPO_ROOT = str(Path(__file__).resolve().parents[3])
# Two watchdog ticks (3 s each) plus slack: a watchdog-killed process is gone by then.
WATCHDOG_WAIT = 7.0

SAMPLE = '''def add(a: int, b: int) -> int:
    return a + b + "not an int"


VALUE: int = add(1, 2)
'''


def pyright_binary() -> str | None:
    """Explicit path or PATH lookup only — never a stat of the real ``~/.hermes`` tree."""
    explicit = os.environ.get("HERMES_LSP_E2E_PYRIGHT")
    if explicit:
        return explicit
    return shutil.which("pyright-langserver")


def make_workspace(root: Path, name: str) -> Path:
    ws = root / name
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "pyrightconfig.json").write_text(
        json.dumps({"include": ["."], "typeCheckingMode": "basic", "reportMissingImports": "none"}),
        encoding="utf-8",
    )
    (ws / "sample.py").write_text(SAMPLE, encoding="utf-8")
    return ws


def run_child(socket_path: Path, ws: Path, binary: str, mode: str) -> dict:
    env = dict(os.environ, PYTHONPATH=REPO_ROOT, PYTHONUNBUFFERED="1")
    proc = subprocess.run(
        [sys.executable, CHILD, str(socket_path), str(ws), binary, mode],
        capture_output=True, text=True, env=env, timeout=180, check=False,
    )
    assert proc.returncode == 0, f"child failed rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr[-2000:]}"
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("{")), None)
    assert line, f"child printed no result: {proc.stdout!r} / {proc.stderr[-2000:]}"
    return json.loads(line)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@pytest.mark.asyncio
async def test_server_survives_the_client_that_initialized_it(tmp_path: Path) -> None:
    binary = pyright_binary()
    if binary is None:
        pytest.skip("pyright-langserver not installed")

    broker = LSPBroker(
        socket_path=tmp_path / "broker.sock", state_path=tmp_path / "broker-state.json", idle_timeout=600.0
    )
    await broker.start()
    task = asyncio.create_task(broker.serve_forever())
    try:
        ws_a = make_workspace(tmp_path, "ws-a")
        ws_b = make_workspace(tmp_path, "ws-b")
        # The children are blocking subprocesses; run them off-loop so the in-process broker
        # keeps serving the socket while they work.
        first = await asyncio.to_thread(run_child, broker.socket_path, ws_a, binary, "abrupt")
        server_pid = int(first["server_pid"])
        assert server_pid > 0 and first["reused"] is False
        assert first["hover"] is True, first

        await asyncio.sleep(WATCHDOG_WAIT)  # >2 watchdog ticks with NO client connected
        assert alive(server_pid), (
            f"pyright {server_pid} died within {WATCHDOG_WAIT}s of its first client exiting — "
            "the initialize processId watchdog still points at a client pid"
        )

        second = await asyncio.to_thread(run_child, broker.socket_path, ws_b, binary, "graceful")
        assert int(second["server_pid"]) == server_pid, "second client was given a different pyright"
        assert second["reused"] is True
        assert second["hover"] is True, second
    finally:
        broker.close()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=30)
