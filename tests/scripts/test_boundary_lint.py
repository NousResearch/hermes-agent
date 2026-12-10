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


_CATALOG = ("CANONICAL_PROVIDERS = [ProviderEntry(*row) for row in (\n"
            "    (\"nous\", \"Nous Portal\", \"d\"),\n    (\"anthropic\", \"Anthropic\", \"d\"),\n)]\n")
_HELPERS = """\
import inspect
from gateway.session import SessionSource


class Box:
    filled = True


def accepts(fn, name):
    return name in inspect.signature(fn).parameters


def probe(source: SessionSource, box: "Box"):
    accepts(source.handler, "x")
    getattr(source, "platform", None)
    hasattr(box, "filled")
    getattr(box, "never_defined_anywhere", None)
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


def edges(exc):
    import os
    return getattr(os, "O_BINARY", 0), getattr(exc, "status_code", None)


def spawn(box, board):
    try:
        if board:
            return box.spawn(1, board=board)
        return box.spawn(1)
    except (TypeError, ValueError):
        return box.spawn(1)
"""
_TURN_PHASE = """\
\"\"\"A phase; the word nous in a docstring is not a provider literal.\"\"\"


def phase(agent):
    agent.model = "m"
    if getattr(agent, "model", None) == "anthropic":
        setattr(agent, "seen", True)
"""


def _blindfold_tree(root: Path) -> None:
    _write(root / "plugins" / "plugin_utils.py")
    _write(root / "hermes_cli" / "models_catalog_static.py", _CATALOG)
    _write(root / "gateway" / "session.py", "class SessionSource:\n    platform = 'cli'\n")
    _write(root / "agent" / "helpers.py", _HELPERS)
    _write(root / "agent" / "turn_phase.py", _TURN_PHASE)


def test_blindfold_rules_find_each_kind_of_contract_guess(tmp_path):
    lint = _load()
    _blindfold_tree(tmp_path)
    assert lint.blindfold(tmp_path) == {
        "BW001_signature_probe": ["agent/helpers.py:10 fn", "agent/helpers.py:14 source.handler"],
        "BW004_typed_receiver_probe": ["agent/helpers.py:15 SessionSource.platform", "agent/helpers.py:16 Box.filled",
                                       "agent/helpers.py:17 Box.never_defined_anywhere"],
        "BW006_test_double_guard": ["agent/helpers.py:27 unittest.mock import", "agent/helpers.py:28 isinstance Mock",
                                    "agent/helpers.py:30 PYTEST_CURRENT_TEST", "agent/helpers.py:30 pytest in sys.modules"],
        "BW007_typeerror_retry": ["agent/helpers.py:20 box.call", "agent/helpers.py:43 box.spawn"],
        # Imported third-party modules and exceptions are edges; a name the tree defines is not dead.
        "dead_probe": ["agent/helpers.py:17 never_defined_anywhere"],
        "turn_reflection": ["agent/turn_phase.py:5 agent.model=", "agent/turn_phase.py:6 getattr",
                            "agent/turn_phase.py:7 setattr"],
        "turn_provider_literal": ["agent/turn_phase.py:6 anthropic"],
    }


def test_a_new_signature_probe_or_dead_probe_fails_the_ratchet(tmp_path):
    lint = _load()
    _blindfold_tree(tmp_path)
    baseline = lint.tally(lint.blindfold(tmp_path))
    assert lint.regressions(baseline, baseline) == []
    _write(tmp_path / "gateway" / "runner.py",
           "import inspect as _inspect\n\n\ndef run(agent):\n"
           "    if 'prelude' in _inspect.signature(agent.run_conversation).parameters:\n"
           "        return getattr(agent, '_lifecycle_gen', None)\n")
    assert lint.regressions(lint.tally(lint.blindfold(tmp_path)), baseline) == [
        "BW001_signature_probe: gateway/runner.py agent.run_conversation (1, baseline 0)",
        "dead_probe: gateway/runner.py _lifecycle_gen (1, baseline 0)",
    ]


_HELPER_CALLERS = """\
import agent.helpers as helper_mod
from agent.helpers import accepts as can_take
from agent.reexport import accepts as reexported


class Other:
    def accepts(self, fn, name):
        return True


def run(agent, other: Other):
    can_take(agent.run_conversation, "prelude")
    helper_mod.accepts(agent.chat, "x")
    reexported(agent.stream, "x")
    other.accepts(agent.unrelated_method, "x")
    Other().accepts(agent.unrelated_ctor, "x")
"""
_SAME_NAME = """\
import inspect


def accepts(fn, name):
    return True


class Adapter:
    def _accepts(self, fn, name):
        return name in inspect.signature(fn).parameters

    def send(self, callback):
        return self._accepts(callback, "x"), accepts(callback, "x")


class Unrelated:
    def _accepts(self, fn, name):
        return True

    def send(self, callback):
        return self._accepts(callback, "y")
"""


def test_signature_helper_calls_resolve_through_imports_not_by_name(tmp_path):
    lint = _load()
    _blindfold_tree(tmp_path)
    _write(tmp_path / "agent" / "reexport.py", "from agent.helpers import accepts\n")
    _write(tmp_path / "gateway" / "callers.py", _HELPER_CALLERS)
    _write(tmp_path / "gateway" / "same_name.py", _SAME_NAME)
    probes = [site for site in lint.blindfold(tmp_path)["BW001_signature_probe"] if site.startswith("gateway/")]
    # An aliased import, a module alias and a re-export reach agent.helpers.accepts; Other.accepts and
    # same_name.accepts share only the name. self._accepts counts in the class whose method probes.
    assert probes == ["gateway/callers.py:12 agent.run_conversation", "gateway/callers.py:13 agent.chat",
                      "gateway/callers.py:14 agent.stream", "gateway/same_name.py:10 fn",
                      "gateway/same_name.py:13 callback"]


_NESTED = """\
class Box:
    filled = True


def typed_twice(box: Box):
    def inner(box: Box):
        return getattr(box, "filled", None)
    return inner


def untyped_shadow(box: Box):
    def inner(box):
        return getattr(box, "filled", None)
    return inner, (lambda box: hasattr(box, "filled"))


def captured(box: Box):
    def inner():
        return getattr(box, "filled", None)
    return inner
"""


def test_typed_receiver_probes_follow_lexical_scope(tmp_path):
    lint = _load()
    _blindfold_tree(tmp_path)
    _write(tmp_path / "gateway" / "nested.py", _NESTED)
    sites = [site for site in lint.blindfold(tmp_path)["BW004_typed_receiver_probe"] if site.startswith("gateway/")]
    # One site for the probe both scopes annotate; none where an untyped def/lambda parameter shadows
    # the typed one; one where a nested def reads the enclosing typed parameter.
    assert sites == ["gateway/nested.py:7 Box.filled", "gateway/nested.py:19 Box.filled"]


def test_blindfold_fails_closed_without_the_provider_catalog(tmp_path, capsys):
    lint = _load()
    _blindfold_tree(tmp_path)
    (tmp_path / "hermes_cli" / "models_catalog_static.py").unlink()
    with pytest.raises(SystemExit) as missing:
        lint.blindfold(tmp_path)
    assert missing.value.code == 2 and "CANONICAL_PROVIDERS" in capsys.readouterr().err
