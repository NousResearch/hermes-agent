"""A process that held a module under its old name keeps that one object when the package moves."""
from __future__ import annotations

import importlib
import sys
import types
from unittest import mock

import pytest

from hermes_agent.compat.finder import Finder
from hermes_agent.compat.moves import MOVES

PACKAGE_INIT = "from hermes_agent.compat.loaded_modules import rebind_loaded_modules\n\nrebind_loaded_modules(__name__)\n"
GATE = "CALLBACKS = {}\n"
FORWARDING_FILE = "import importlib\nimport sys\n\nsys.modules[__name__] = importlib.import_module('rebind_probe_current.gate')\n"


@pytest.fixture
def layouts(tmp_path, monkeypatch):
    """The tree before the move and the tree after it; the test puts each on the path in turn."""
    before, after = tmp_path / "before", tmp_path / "after"
    (after / "rebind_probe_current").mkdir(parents=True)
    before.mkdir()
    (before / "rebind_probe_old_gate.py").write_text(GATE, encoding="utf-8")
    (after / "rebind_probe_old_gate.py").write_text(FORWARDING_FILE, encoding="utf-8")
    (after / "rebind_probe_current" / "__init__.py").write_text(PACKAGE_INIT, encoding="utf-8")
    (after / "rebind_probe_current" / "gate.py").write_text(GATE, encoding="utf-8")
    # The suite's strict finder refuses old names; a running process has the forwarding one.
    for tree, package in ((before, "rebind_probe_tools"), (after, "rebind_probe_bots")):
        (tree / package / "desktop").mkdir(parents=True)
        for folder in (tree / package, tree / package / "desktop"):
            (folder / "__init__.py").write_text(PACKAGE_INIT if tree is after else "", encoding="utf-8")
        (tree / package / "desktop" / "runtime.py").write_text("PUBLISHED = {}\n", encoding="utf-8")
    (after / "rebind_probe_bots" / "desktop" / "resources.py").write_text(
        "from rebind_probe_bots.desktop import runtime\n", encoding="utf-8")
    monkeypatch.setattr(sys, "meta_path", [f for f in sys.meta_path if not isinstance(f, Finder)])
    with mock.patch.dict(MOVES, {"rebind_probe_old_gate": "rebind_probe_current.gate",
                                 "rebind_probe_tools.desktop": "rebind_probe_bots.desktop"}):
        yield before, after
    for name in [n for n in sys.modules if n.startswith("rebind_probe_")]:
        del sys.modules[name]


def test_code_loaded_after_the_move_gets_the_module_the_process_already_holds(layouts, monkeypatch):
    before, after = layouts
    monkeypatch.syspath_prepend(str(before))
    import rebind_probe_old_gate as held

    held.CALLBACKS["session"] = "notifier"
    sys.path.remove(str(before))
    monkeypatch.syspath_prepend(str(after))
    importlib.invalidate_caches()

    import rebind_probe_current
    from rebind_probe_current import gate

    assert gate is held and rebind_probe_current.gate is held
    assert importlib.import_module("rebind_probe_current.gate") is held
    assert gate.CALLBACKS == {"session": "notifier"}


def test_an_old_path_file_that_forwards_ends_as_the_current_module(layouts, monkeypatch):
    _before, after = layouts
    monkeypatch.syspath_prepend(str(after))

    import rebind_probe_old_gate as by_old_name
    from rebind_probe_current import gate

    assert by_old_name is gate
    assert gate.__name__ == "rebind_probe_current.gate" and gate.CALLBACKS == {}


def test_a_package_that_moved_whole_keeps_its_loaded_modules_and_finds_its_new_ones(layouts, monkeypatch):
    before, after = layouts
    monkeypatch.syspath_prepend(str(before))
    import rebind_probe_tools.desktop.runtime as held

    held.PUBLISHED["display"] = ":7"
    sys.path.remove(str(before))
    monkeypatch.syspath_prepend(str(after))
    importlib.invalidate_caches()

    import rebind_probe_bots.desktop.resources as added_by_the_update

    assert added_by_the_update.runtime is held
    assert added_by_the_update.runtime.PUBLISHED == {"display": ":7"}


def test_a_process_whose_table_predates_the_move_reads_the_rows_from_the_tree(monkeypatch):
    held = types.ModuleType("tools.browser_session")
    held.OPEN_SESSIONS = {"task": "ws://127.0.0.1:9222"}
    monkeypatch.setitem(sys.modules, "tools.browser_session", held)
    for name in [n for n in sys.modules if n == "browser" or n.startswith("browser.")]:
        monkeypatch.delitem(sys.modules, name)
    with mock.patch.dict(MOVES):
        for old in [old for old, new in MOVES.items() if new.startswith("browser.")]:
            del MOVES[old]

        current = importlib.import_module("browser.session")

    assert current is held and current.OPEN_SESSIONS == {"task": "ws://127.0.0.1:9222"}
