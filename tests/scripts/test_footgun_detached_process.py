"""check-windows-footguns.py: DETACHED_PROCESS is flagged in every spelling the tree has used."""
import importlib.util
import sys
from pathlib import Path

import pytest

RULE = "DETACHED_PROCESS creation flag"


@pytest.fixture(scope="module")
def linter():
    path = Path(__file__).resolve().parents[2] / "scripts/check-windows-footguns.py"
    spec = importlib.util.spec_from_file_location("detached_process_footguns", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _hits(linter, tmp_path, source):
    path = tmp_path / "input.py"
    path.write_text(source + "\n", encoding="utf-8")
    rules = [r for r in linter.FOOTGUNS if r.name == RULE]
    assert rules, f"rule {RULE!r} is missing"
    return [line for line, _, _ in linter.scan_file(path, rules)]


@pytest.mark.parametrize("source", [
    'flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)',
    "kwargs = {'creationflags': subprocess.DETACHED_PROCESS}",
    "proc = subprocess.Popen(args, close_fds=True, creationflags=0x00000008 | 0x00000200 | 0x01000000)",
    "subprocess.run(argv, creationflags=0x8)",
])
def test_detached_process_is_flagged(linter, tmp_path, source):
    assert _hits(linter, tmp_path, source) == [1]


@pytest.mark.parametrize("source", [
    'flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)',
    "proc = subprocess.Popen(args, creationflags=0x08000000 | 0x00000200 | 0x01000000)",
    "_MOVE_WRITE_THROUGH = 0x00000008",
    "# DETACHED_PROCESS made every descendant flash",
    'flags = getattr(subprocess, "DETACHED_PROCESS", 0)  # windows-footgun: ok — a GUI browser opens no console',
])
def test_hidden_console_flags_comments_and_marked_lines_pass(linter, tmp_path, source):
    assert _hits(linter, tmp_path, source) == []
