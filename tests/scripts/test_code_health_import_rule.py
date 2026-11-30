"""PLC0415 in the code-health ratchet: under tools/, an import inside a function that main does
not already have fails; the ones main has stay, and a waived lazy import passes."""

from __future__ import annotations

import pytest

from tests.scripts.test_code_health import _commit, _repo, _verdict

_BASE = "def existing():\n    import json\n    return json\n"
_ADDED = "\n\ndef added():\n    import shlex\n    return shlex\n"
_WAIVED = "\n\ndef added():\n    import shlex  # health: allow PLC0415 -- optional extra\n    return shlex\n"
_EDITED = "def existing():\n    import json\n    return json.dumps({})\n"


@pytest.mark.parametrize("path, text, blocks", [
    ("tools/a.py", _BASE + _ADDED, True),
    ("tools/pkg/a.py", _BASE + _ADDED, True),
    ("tools/a.py", _BASE + _WAIVED, False),
    ("tools/a.py", _EDITED, False),
    ("pkg/a.py", _BASE + _ADDED, False),
])
def test_new_function_level_imports_under_tools_block(tmp_path, capsys, path, text, blocks):
    repo, _ = _repo(tmp_path)
    base = _commit(repo, {path: _BASE})
    code, out = _verdict(repo, base, {path: text}, capsys)
    assert code == (1 if blocks else 0), out
    if blocks:
        assert f"{path}:7  PLC0415" in out, out


@pytest.mark.parametrize("before, after", [
    ("from tools.helper import value", "from pkg.helper import value"),
    ("from tools import helper as moved", "from pkg import helper as moved"),
    ("from tools import old_helper", "from pkg import helper as old_helper"),
    ("from tools import helper as helper", "from pkg import helper as helper"),
    ("from tools import (helper)", "from pkg import (helper)"),
])
def test_an_import_that_follows_a_renamed_module_is_not_new(tmp_path, capsys, before, after):
    """A module that leaves tools/ gets no MOVES key; the function-level import that names it is the base's."""
    repo, _ = _repo(tmp_path)
    helper = "VALUE = 1\n\n\ndef value():\n    return VALUE\n"
    caller = "def existing():\n    {statement}\n    return 1\n"
    old_path = "tools/old_helper.py" if "old_helper" in before else "tools/helper.py"
    base = _commit(repo, {old_path: helper, "tools/caller.py": caller.format(statement=before)})
    code, out = _verdict(repo, base, {old_path: None, "pkg/helper.py": helper,
                                      "tools/caller.py": caller.format(statement=after)}, capsys)
    assert code == 0, out
