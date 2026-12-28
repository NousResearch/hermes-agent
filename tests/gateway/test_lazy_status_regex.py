"""Startup-laziness contract for the gateway compression status regexes.

``gateway.run`` used to import ``agent.conversation_compression`` at module import only to build two
status-line regexes from its template constants; that module's graph (auxiliary_client -> codex_runtime ->
display -> tools.results) sits on the gateway boot path. The regexes now compile on first use in
``gateway.run_status_filter``, and the remaining import links that pulled the graph in
(``agent.turn_context``, ``gateway.run``'s ``agent.conversation_loop`` constant) are lazy as well.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_lazy_regex_compiles_on_first_use_and_delegates():
    from gateway.run_status_filter import LazyRegex

    builds = []

    def build():
        builds.append(1)
        return re.compile(r"abc")

    rx = LazyRegex(build)
    assert builds == []
    match = rx.search("zabc")
    assert match is not None and match.start() == 1
    assert builds == [1]
    assert rx.match("abc") and rx.fullmatch("abc") and rx.pattern == "abc"
    assert builds == [1]


def test_importing_gateway_run_does_not_load_conversation_compression(tmp_path):
    code = (
        "import sys, gateway.run\n"
        "loaded = [m for m in ('agent.conversation_compression', 'agent.conversation_loop') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    env = dict(os.environ)
    env["HERMES_HOME"] = str(tmp_path / "hermes-home")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH", "")]))
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
