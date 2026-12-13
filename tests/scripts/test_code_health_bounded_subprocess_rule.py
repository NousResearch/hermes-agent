"""HX019: a ``subprocess.run(timeout=)`` that captures output is still unbounded on Windows.

``run()`` kills the direct child on ``TimeoutExpired`` and then drains the captured pipes with no
deadline, so a descendant holding the inherited stdout handle hangs the caller for ever. The rule is
scoped to the startup-path modules converted to ``bounded_probe_run`` — that is the gate which keeps
the class from regrowing there.
"""

from __future__ import annotations

import ast
import re
import shutil
import sys
from pathlib import Path

import pytest

from scripts.code_health.py_rules import CHECKERS, Ctx, canonical_tree
from tests.scripts.test_code_health import _repo, _verdict


def _ratchet_ruff_ready() -> bool:
    """The repo-level run needs the pinned ruff; this host may not have it (CI installs it)."""
    return bool(shutil.which("ruff")) or (Path(sys.prefix) / "Scripts" / "ruff.exe").exists()

_CAPTURED_RUN = """\
import subprocess


def probe():
    return subprocess.run(["git", "status"], timeout=5, capture_output=True, check=False)


def inherits_stdio():
    return subprocess.run(["journalctl", "-n", "20"], timeout=10, check=False)


def devnull():
    return subprocess.run(["x"], timeout=5, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def waived():
    # health: allow HX019 -- this probe inherits our stdio, there is no pipe to drain
    return subprocess.run(["y"], timeout=5, capture_output=True)
"""


@pytest.mark.skipif(not _ratchet_ruff_ready(), reason="needs the pinned ruff (CI installs it)")
def test_captured_timeout_run_blocks_on_a_startup_path_and_honours_the_waiver(tmp_path, capsys):
    repo, base = _repo(tmp_path)
    tree: dict[str, str | None] = {
        "hermes_cli/gateway.py": _CAPTURED_RUN,
        "hermes_cli/clipboard.py": _CAPTURED_RUN,  # outside the rule's scope for now
    }
    code, out = _verdict(repo, base, tree, capsys)
    flagged = {(m[1], int(m[2])) for m in re.finditer(r"^(\S+):(\d+)  HX019", out, re.MULTILINE)}
    assert code == 1
    assert flagged == {("hermes_cli/gateway.py", 5)}
    assert "hermes_cli/gateway.py:19  HX019" in out.split("Allowed by comment")[1]


@pytest.mark.parametrize("src, flagged", [
    ('import subprocess\nsubprocess.run(["a"], timeout=5, capture_output=True)\n', True),
    ('import subprocess\nsubprocess.run(["a"], timeout=5, stdout=subprocess.PIPE)\n', True),
    ('import subprocess\nsubprocess.run(["a"], timeout=5, stderr=subprocess.PIPE)\n', True),
    ('import subprocess\nsubprocess.run(["a"], timeout=5)\n', False),
    ('import subprocess\nsubprocess.run(["a"], timeout=5, stdout=subprocess.DEVNULL)\n', False),
    ('import subprocess\nsubprocess.run(["a"], timeout=5, capture_output=False)\n', False),
    ('import subprocess\n_CAP = dict(capture_output=True)\n'
     'subprocess.run(["a"], timeout=5, **_CAP)\n', True),  # the shape every converted gateway site had
    ('import subprocess\nsubprocess.run(["a"], timeout=5, **{"stdout": None})\n', False),
    ('import subprocess\nsubprocess.run(["a"], capture_output=True)\n', False),  # HX006's shape
    ('from hermes_cli._subprocess_compat import bounded_probe_run\n'
     'bounded_probe_run(["a"], timeout=5)\n', False),
])
def test_hx019_shapes(src, flagged):
    assert bool(list(CHECKERS["HX019"](canonical_tree(ast.parse(src)), Ctx()))) is flagged, src
