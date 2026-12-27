"""Tests for the ``subprocess text=True without explicit encoding=`` footgun
rule in ``scripts/check-windows-footguns.py``.

This rule (added alongside PR #60741) catches ``subprocess.run/Popen/call/
check_output/check_call(..., text=True, ...)`` calls that don't pass an
explicit ``encoding=``. On Chinese Windows (cp936/GBK) and other non-UTF-8
default codepages, ``text=True`` without ``encoding=`` decodes child output
with ``locale.getpreferredencoding(False)`` and crashes ``_readerthread``
with ``UnicodeDecodeError`` on non-default-codepage bytes.

See issues #47939, #53428, #57238.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LINTER_PATH = REPO_ROOT / "scripts" / "check-windows-footguns.py"


def _load_linter_module():
    """Import the linter script as a module (it's not a package).

    Register the module in sys.modules BEFORE exec_module so that
    ``@dataclass`` can resolve ``cls.__module__`` via
    ``sys.modules.get(cls.__module__).__dict__`` (CPython 3.11+ dataclass
    internals require this).
    """
    spec = importlib.util.spec_from_file_location("check_windows_footguns", LINTER_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_windows_footguns"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def linter():
    return _load_linter_module()


RULE_NAME = "subprocess text=True without explicit encoding="


@pytest.mark.parametrize("line, flagged", [
    ('    out = subprocess.check_output(["git", "status"], text=True)', True),
    ("    subprocess.run(cmd, text = True, timeout=10)", True),
    # .run( without an explicit subprocess. prefix is still a subprocess call
    ("    result = obj.run(cmd, text=True)", True),
    ("    # subprocess.run(cmd, text=True) — example", False),
    ("    config.text = True", False),
    ('    msg = "use text=True carefully"', False),
])
def test_text_mode_without_encoding_is_flagged(linter, tmp_path, line, flagged):
    path = tmp_path / "input.py"
    path.write_text(line + "\n", encoding="utf-8")
    rules = [rule for rule in linter.FOOTGUNS if rule.name == RULE_NAME]
    assert len(rules) == 1
    assert [n for n, _, _ in linter.scan_file(path, rules)] == ([1] if flagged else [])
