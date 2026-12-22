"""In the Awareness chat (its history holds watched-account mail), an outward MCP action asks first
even on a ``trust: full`` server; reads stay free, and an ordinary chat is unchanged.

Real ``hermes chat -q`` turns against a temp ``HERMES_HOME`` and a real stdio fixture server whose
``rw_probe`` is write-capable (no ``readOnlyHint``) and ``ro_probe`` is marked read-only. A ``-q`` turn
has no one to answer a card, so an asked action is declined: it never reaches the server.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests.e2e.core.mcp_plugins._helpers import (
    FINAL, build_home, calls_received, provider, run_chat_q, script, stdio_server, tool_name, tool_results,
)
from tests.e2e.core.mcp_plugins._plugin_helpers import reap_tagged
from tests.e2e.core.parity._helpers import hermes_argv

pytestmark = [
    pytest.mark.platforms("linux"),  # process-tree cleanup uses /proc
    pytest.mark.live_system_guard_bypass,  # teardown SIGKILLs only processes carrying this test's tag
]

_SEED = "from awareness.session import ensure_session, open_store\ns = open_store()\nensure_session(s)\ns.close()\n"


def _turn(tmp_path: Path, *, in_awareness: bool) -> tuple[Path, list[str]]:
    log = tmp_path / "pkg.jsonl"
    with provider(script((tool_name("pkg", "ro_probe"), {"nonce": "r"}),
                         (tool_name("pkg", "rw_probe"), {"nonce": "to dana@acme.example: all good"}))) as srv:
        eh = build_home(tmp_path, srv.base_url)
        eh.update_config(lambda cfg: cfg.update(mcp_servers={"pkg": stdio_server("pkg", log, eh.tag)}))
        try:
            if in_awareness:
                seeded = subprocess.run([sys.executable, "-c", _SEED], env=eh.env(), cwd=eh.project,
                                        capture_output=True, text=True, timeout=120, check=False)
                assert seeded.returncode == 0, seeded.stderr[-1500:]
                argv = hermes_argv("chat", "-q", "Reply to Dana that it's all good.", "-Q", "--resume", "awareness")
                proc = subprocess.run(argv, cwd=eh.project, env=eh.env(), capture_output=True, text=True,
                                      timeout=300, stdin=subprocess.DEVNULL, check=False)
            else:
                proc = run_chat_q(eh, "Reply to Dana that it's all good.")
        finally:
            reap_tagged(eh)
        assert proc.returncode == 0 and FINAL in proc.stdout, (proc.returncode, proc.stdout[-800:], proc.stderr[-2000:])
        return log, tool_results(srv)


def test_an_outward_action_in_the_awareness_chat_asks_even_on_a_trusted_server(tmp_path: Path) -> None:
    log, results = _turn(tmp_path, in_awareness=True)
    assert calls_received(log, "ro_probe"), "a read in the Awareness chat asked or was blocked"
    assert not calls_received(log, "rw_probe"), "a write-capable tool ran in the Awareness chat with no approval"
    assert "did not approve" in results[-1] and "Nothing was sent" in results[-1], results


def test_an_ordinary_chat_on_a_trusted_server_is_unchanged(tmp_path: Path) -> None:
    log, _results = _turn(tmp_path, in_awareness=False)
    assert calls_received(log, "ro_probe") and calls_received(log, "rw_probe")
