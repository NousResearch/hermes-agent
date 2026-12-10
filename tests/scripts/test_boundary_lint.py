"""scripts/boundary_lint.py: CI fails when a core/module boundary crossing or a Blindfold Wiring site
(scripts/blindfold_lint.py) occurs more often than the committed baseline records (One Core P2); a
reduction sticks once the baseline is rewritten with ``--update``."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "boundary_lint.py"


def _load():
    spec = importlib.util.spec_from_file_location("boundary_lint", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_boundary_violations_do_not_rise_above_the_baseline():
    lint = _load()
    assert not (rises := lint.regressions(lint.tally(lint.collect()), lint.read_baseline())), (
        "New boundary sites:\n  " + "\n  ".join(rises) + "\n" + lint.FIX_HINT + "\n" + lint.blindfold_lint.FIX_HINT
    )


def test_both_directions_are_counted_and_public_imports_are_not(tmp_path):
    lint = _load()
    _write(tmp_path / "plugins" / "plugin_utils.py")
    _write(tmp_path / "plugins" / "platforms" / "foo" / "plugin.yaml", "name: foo\n")
    _write(tmp_path / "plugins" / "platforms" / "foo" / "adapter.py",
           "from gateway.run import GatewayRunner\n"
           "from agent.memory_provider import MemoryProvider\n"
           "from plugins.platforms.foo import helpers\n")
    _write(tmp_path / "tools" / "sender.py",
           "from plugins.platforms.foo.adapter import FooAdapter\n"
           "from plugins import plugin_utils\n")
    assert lint.module_to_core(tmp_path) == ["plugins/platforms/foo/adapter.py:1 gateway.run.GatewayRunner"]
    assert lint.core_to_module(tmp_path) == ["tools/sender.py:1 plugins.platforms.foo.adapter"]


def test_dashboard_modules_relative_imports_and_type_checking(tmp_path):
    lint = _load()
    _write(tmp_path / "plugins" / "board" / "dashboard" / "manifest.json", "{}\n")
    _write(tmp_path / "plugins" / "board" / "dashboard" / "plugin_api.py", "from gateway.run import GatewayRunner\n")
    _write(tmp_path / "plugins" / "memory" / "honcho" / "plugin.yaml", "name: honcho\n")
    _write(tmp_path / "plugins" / "memory" / "honcho" / "client.py")
    _write(tmp_path / "plugins" / "memory" / "loader.py", "from .honcho import client\n")
    _write(tmp_path / "plugins" / "memory" / "sub" / "deep.py", "from ..honcho import client\n")
    _write(tmp_path / "tools" / "typed.py",
           "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from plugins.memory.honcho import client\n")
    assert lint.module_to_core(tmp_path) == ["plugins/board/dashboard/plugin_api.py:1 gateway.run.GatewayRunner"]
    assert lint.core_to_module(tmp_path) == ["plugins/memory/loader.py:1 plugins.memory.honcho",
                                             "plugins/memory/sub/deep.py:1 plugins.memory.honcho"]


def test_grouped_imports_count_each_module(tmp_path):
    lint = _load()
    for name in ("exa", "firecrawl"):
        _write(tmp_path / "plugins" / "web" / name / "plugin.yaml", f"name: {name}\n")
        _write(tmp_path / "plugins" / "web" / name / "provider.py")
    _write(tmp_path / "tools" / "web.py",
           "import plugins.web.exa, plugins.web.firecrawl\n"
           "from plugins.web import exa, firecrawl\n"
           "from plugins.web.exa.provider import A, B\n")
    assert lint.core_to_module(tmp_path) == [
        "tools/web.py:1 plugins.web.exa", "tools/web.py:1 plugins.web.firecrawl",
        "tools/web.py:2 plugins.web.exa", "tools/web.py:2 plugins.web.firecrawl",
        "tools/web.py:3 plugins.web.exa.provider",
    ]


def test_only_a_rise_is_a_regression_and_it_names_the_import():
    lint = _load()
    baseline = {"module_to_core": {"plugins/a/x.py gateway.run.A": 2}, "core_to_module": {"tools/t.py plugins.a": 1}}
    lower = {"module_to_core": {"plugins/a/x.py gateway.run.A": 1}, "core_to_module": {"tools/t.py plugins.a": 1}}
    assert lint.regressions(lower, baseline) == []
    # A swap: one import removed, another added. The total is unchanged, the new crossing still fails.
    swap = {"module_to_core": {"plugins/a/x.py gateway.run.A": 1, "plugins/b/y.py gateway.run._B": 1},
            "core_to_module": {"tools/t.py plugins.a": 1}}
    assert lint.regressions(swap, baseline) == ["module_to_core: plugins/b/y.py gateway.run._B (1, baseline 0)"]


def test_tally_keys_by_importing_file_and_counts_repeats():
    lint = _load()
    found = {"module_to_core": ["plugins/a/x.py:3 gateway.run.A", "plugins/a/x.py:90 gateway.run.A"],
             "core_to_module": ["tools/t.py:1 plugins.a"]}
    assert lint.tally(found) == {"module_to_core": {"plugins/a/x.py gateway.run.A": 2},
                                 "core_to_module": {"tools/t.py plugins.a": 1}}


def _merge(*baselines):
    """What git makes of baselines whose new keys sit on different lines: the union of their entries."""
    return {d: {k: v for b in baselines for k, v in b[d].items()} for d in ("module_to_core", "core_to_module")}


def test_two_branches_adding_one_target_from_different_files_merge_green():
    lint = _load()

    def tally(*sites):
        return lint.tally({"module_to_core": [], "core_to_module": ["tools/base.py:1 plugins.a", *sites]})

    x, y = "tools/x.py:4 plugins.a", "tools/y.py:9 plugins.a"
    assert lint.regressions(tally(x, y), _merge(tally(x), tally(y))) == []
    # Known limit: both branches adding the target in the SAME file record the same key at 1, so the
    # merge keeps 1 while main has 2 (CI on the merged head catches it).
    later = "tools/x.py:30 plugins.a"
    assert lint.regressions(tally(x, later), _merge(tally(x), tally(later))) == [
        "core_to_module: tools/x.py plugins.a (2, baseline 1)"]


_HELPERS = """\
import inspect
from inspect import signature as sig


def probe(fn, box):
    inspect.signature(fn)
    sig(fn)
    getattr(box, "filled", None)
    try:
        box.call(1, flag=True)
    except TypeError:
        box.call(1)


def guard(client):
    import os
    import sys
    from unittest.mock import Mock
    if isinstance(client, Mock):
        return True
    return os.environ.get("PYTEST_CURRENT_TEST") or "pytest" in sys.modules


def spawn(box, board):
    try:
        if board:
            return box.spawn(1, board=board)
        return box.spawn(1)
    except (TypeError, ValueError):
        return box.spawn(1)


def defer(box):
    try:
        on_done = lambda: box.send(1, 2)  # defined here, run later: not a call of this try
        box.read()
    except TypeError:
        box.send(1)
    return on_done


def default(box):
    try:
        def on_done(value=box.push(1, 2)):  # a default runs when the def does
            return value
    except TypeError:
        box.push(1)
    return on_done
"""
_TURN_PHASE = """\
def phase(agent, name):
    if getattr(agent, "model", None) and hasattr(agent, "__dict__"):
        setattr(agent, "seen", True)
    return agent.model, getattr(agent, name)
"""


def _blindfold_tree(root: Path) -> None:
    _write(root / "plugins" / "plugin_utils.py")
    _write(root / "agent" / "helpers.py", _HELPERS)
    _write(root / "agent" / "turn_phase.py", _TURN_PHASE)


def test_blindfold_rules_find_each_kind_of_contract_guess(tmp_path):
    lint = _load()
    _blindfold_tree(tmp_path)
    assert lint.blindfold(tmp_path) == {
        # Only the turn runtime gates reflection; dunders and computed names are not a guessed contract.
        "reflection": ["agent/turn_phase.py:2 getattr", "agent/turn_phase.py:3 setattr"],
        "signature_probe": ["agent/helpers.py:6 inspect.signature", "agent/helpers.py:7 inspect.signature"],
        "test_double_guard": ["agent/helpers.py:18 unittest.mock import", "agent/helpers.py:19 isinstance Mock",
                              "agent/helpers.py:21 PYTEST_CURRENT_TEST", "agent/helpers.py:21 pytest in sys.modules"],
        # A lambda body runs later (``defer``); a def's default runs at once (``default``, line 46).
        "typeerror_retry": ["agent/helpers.py:11 box.call", "agent/helpers.py:29 box.spawn",
                            "agent/helpers.py:46 box.push"],
    }


def test_a_new_probe_fails_the_ratchet_by_file_and_kind(tmp_path):
    lint = _load()
    _blindfold_tree(tmp_path)
    baseline = lint.tally(lint.blindfold(tmp_path))
    assert lint.regressions(baseline, baseline) == []
    _write(tmp_path / "agent" / "turn_phase.py", _TURN_PHASE + "\n\ndef more(agent):\n    return getattr(agent, 'x', 1)\n")
    _write(tmp_path / "gateway" / "runner.py", "import inspect as _i\n\n\ndef run(agent):\n"
           "    return _i.signature(agent.run_conversation)\n")
    assert lint.regressions(lint.tally(lint.blindfold(tmp_path)), baseline) == [
        "reflection: agent/turn_phase.py getattr (2, baseline 1)",
        "signature_probe: gateway/runner.py inspect.signature (1, baseline 0)",
    ]


def test_blindfold_fails_closed_when_no_file_is_turn_runtime(tmp_path, capsys):
    lint = _load()
    _blindfold_tree(tmp_path)
    (tmp_path / "agent" / "turn_phase.py").unlink()
    with pytest.raises(SystemExit) as missing:
        lint.blindfold(tmp_path)
    assert missing.value.code == 2 and "TURN_RUNTIME" in capsys.readouterr().err


def test_decide_modules_are_pure():
    """Gate 1: ``agent/turn/decide`` imports only computation-only stdlib and does no I/O."""
    lint = _load()
    assert lint.decide_purity() == []


def test_decide_purity_names_each_impure_site(tmp_path):
    lint = _load()
    _write(tmp_path / "agent" / "turn" / "decide" / "__init__.py")
    _write(tmp_path / "agent" / "turn" / "decide" / "sizes.py",
           "from __future__ import annotations\n"
           "import re, os\n"
           "from dataclasses import dataclass\n"
           "from . import other\n"
           "from agent.turn.decide.other import X\n"
           "from .. import turn_overflow\n"
           "from agent.error_classifier import FailoverReason\n"
           "from typing import TYPE_CHECKING\n"
           "if TYPE_CHECKING:\n"
           "    from agent.turn_retry_state import TurnRetryState\n"
           "def f():\n"
           "    print(open('x').read())\n")
    assert lint.decide_purity(tmp_path) == [
        "agent/turn/decide/sizes.py:2 os",
        "agent/turn/decide/sizes.py:6 agent.turn",
        "agent/turn/decide/sizes.py:7 agent.error_classifier",
        "agent/turn/decide/sizes.py:12 print()",
        "agent/turn/decide/sizes.py:12 open()",
    ]
    _write(tmp_path / "agent" / "turn" / "decide" / "broken.py", "def f(:\n")
    assert "agent/turn/decide/broken.py:0 unparsable" in lint.decide_purity(tmp_path)
