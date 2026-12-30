"""The ``agent.compaction.turn`` collapse keeps processes that started before ``hermes update`` working.

The eight turn modules folded into ``preflight_flow`` and ``runtime_bridge``, paths no release or canary
shipped. Each case runs in a fresh interpreter: a process that outlived the update imports some old
turn paths lazily from code it had already loaded, so their shims must resolve without the compat
finder, even while it still holds older copies of every module the new ones depend on; the other old
paths resolve through the finder, and ``import agent.compaction.turn`` stays light.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
PREFLIGHT = "agent.compaction.turn.preflight_flow"
BRIDGE = "agent.compaction.turn.runtime_bridge"
NEW_MODULES = (PREFLIGHT, BRIDGE)

# Old paths a release or canary imports lazily (required_names.py): each has a generated shim.
SHIMMED = {
    "agent.compaction.compression_automation": BRIDGE,
    "agent.compaction.session_host": BRIDGE,
    "agent.compaction.turn_context_compaction": PREFLIGHT,
    "agent.compaction.turn_preflight": PREFLIGHT,
    "agent.compression_automation": BRIDGE,
    "agent.turn_context_compaction": PREFLIGHT,
    "agent.turn_preflight": PREFLIGHT,
    "agent.turn_preflight_gate": PREFLIGHT,
}

_TURN_START = ("CompactionOutcome", "_codex_native_auto_compaction", "idle_compaction_admission",
               "idle_reference_timestamp", "run_turn_start_compaction")
_PRUNE = ("_project_instead_of_summary", "_proactive_tool_result_prune", "_prune_hook")
# Every name a release or canary (v0.21.6 onward) imports through those paths inside a function,
# plus the gate the v0.21.6..v1.1.0 agent/turn_preflight.py imported from agent.turn_preflight_gate.
RELEASE_NAMES = {
    "agent.compaction.compression_automation": ("carry_compression_automation",),
    "agent.compaction.session_host": ("agent_compaction_session", "engine_policy", "reset_engine_compaction_session"),
    "agent.compaction.turn_context_compaction": _TURN_START,
    "agent.compaction.turn_preflight": _PRUNE,
    "agent.compression_automation": ("carry_compression_automation",),
    "agent.turn_context_compaction": _TURN_START,
    "agent.turn_preflight": _PRUNE,
    "agent.turn_preflight_gate": ("run_preflight_gate",),
}

# Old paths no release imports lazily: the compat finder (moves.py) covers them.
FINDER_ONLY = {
    "agent.compaction.compression_facade": BRIDGE,
    "agent.compaction.runtime_session_compression": BRIDGE,
    "agent.compaction.turn_compaction_guard": PREFLIGHT,
    "agent.compaction.turn_preflight_gate": PREFLIGHT,
    "agent.compaction.turn.automation": BRIDGE,
    "agent.compaction.turn.compaction_guard": PREFLIGHT,
    "agent.compaction.turn.context_compaction": PREFLIGHT,
    "agent.compaction.turn.facade": BRIDGE,
    "agent.compaction.turn.preflight": PREFLIGHT,
    "agent.compaction.turn.preflight_gate": PREFLIGHT,
    "agent.compaction.turn.runtime_session": BRIDGE,
    "agent.compaction.turn.session_host": BRIDGE,
    "agent.compression_facade": BRIDGE,
    "agent.runtime_session_compression": BRIDGE,
}

_OLD_TURN_PATH = re.compile(
    r"agent[./]compaction[./]turn[./](preflight|preflight_gate|context_compaction|compaction_guard|facade|automation"
    r"|runtime_session|session_host)\b"
)


def _run(code: str) -> None:
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=REPO, capture_output=True,
                          text=True, check=False, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _source(module: str) -> ast.Module:
    return ast.parse((REPO / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))


def _is_module(name: str) -> bool:
    path = REPO / name.replace(".", "/")
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def _first_party_dependencies() -> list[str]:
    """Every ``agent`` module the new modules import anywhere in their source (function-local included)."""
    found: set[str] = set()
    for module in NEW_MODULES:
        for node in ast.walk(_source(module)):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
                found.update(n for n in names if n.split(".")[0] == "agent" and _is_module(n))
    # The new modules ship together, so one importing the other is never a stale read.
    return sorted(found - {"agent", "agent.compaction", "agent.compaction.turn", *NEW_MODULES})


@pytest.mark.parametrize(("old", "new"), sorted(SHIMMED.items()))
def test_lazily_imported_old_path_shim_resolves_without_the_compat_finder(old: str, new: str) -> None:
    _run(f"""
        import importlib, sys
        assert "hermes_agent.compat" not in sys.modules
        old = importlib.import_module({old!r})
        assert old is importlib.import_module({new!r})
        missing = [name for name in {RELEASE_NAMES[old]!r} if not hasattr(old, name)]
        assert not missing, missing
    """)


@pytest.mark.parametrize("old", sorted(SHIMMED))
def test_old_path_shim_loads_beside_a_pre_update_process_s_stale_modules(old: str) -> None:
    """A pre-update process holds older copies of the modules the new ones import (here: empty ones, the
    worst case): importing an old path through its shim must not read a single name from them."""
    stale = _first_party_dependencies()
    assert {"agent.turn_context", "agent.compaction.conversation_compression", "agent.session_activity"} <= set(stale)
    _run(f"""
        import importlib, sys, types
        import agent, agent.compaction, agent.compaction.turn
        for name in {stale!r}:
            sys.modules[name] = types.ModuleType(name)
        old = importlib.import_module({old!r})
        missing = [name for name in {RELEASE_NAMES[old]!r} if getattr(old, name, None) is None]
        assert not missing, missing
    """)


@pytest.mark.parametrize(("old", "new"), sorted(FINDER_ONLY.items()))
def test_unshimmed_old_path_resolves_through_the_compat_finder(old: str, new: str) -> None:
    _run(f"""
        import importlib, importlib.util
        from pathlib import Path
        assert importlib.util.find_spec({new!r}) is not None
        assert not Path({old!r}.replace(".", "/") + ".py").exists()
        from hermes_agent.compat import install
        install()
        assert importlib.import_module({old!r}) is importlib.import_module({new!r})
    """)


def test_moves_point_every_old_turn_path_straight_at_a_new_module() -> None:
    from hermes_agent.compat.moves import MOVES

    for old, new in {**SHIMMED, **FINDER_ONLY}.items():
        assert MOVES[old] == new, old
    assert not [old for old, new in MOVES.items() if _OLD_TURN_PATH.fullmatch(new)]


def test_new_modules_import_nothing_first_party_at_module_level() -> None:
    for module in NEW_MODULES:
        eager = []
        for node in _source(module).body:
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            if any(name != "__future__" and name.split(".")[0] not in sys.stdlib_module_names for name in names):
                eager.append(ast.unparse(node))
        assert not eager, (module, eager)


def test_import_agent_compaction_turn_stays_isolated_from_the_orchestrators() -> None:
    _run(f"""
        import sys
        import agent.compaction
        import agent.compaction.turn
        assert "agent.compaction.context_compressor" not in sys.modules
        assert "agent.conversation_compression" not in sys.modules
        assert "agent.compaction.conversation_compression" not in sys.modules
        assert not [name for name in sys.modules if name.startswith("agent.compaction.turn.")]
        before = set(sys.modules)
        import {PREFLIGHT}, {BRIDGE}
        first_party = ("agent", "gateway", "hermes_cli", "tools", "persistence")
        added = sorted(name for name in set(sys.modules) - before if name.split(".")[0] in first_party)
        assert added == {sorted(NEW_MODULES)!r}, added
    """)


def test_no_caller_names_a_folded_turn_module() -> None:
    this = Path(__file__).resolve()
    paths = [REPO / "run_agent.py"]
    for top in ("agent", "gateway", "tui_gateway", "hermes_cli", "acp_adapter", "cron", "tools", "persistence",
                "plugins", "scripts", "tests"):
        paths.extend((REPO / top).rglob("*.py"))
    offenders = [str(path.relative_to(REPO)) for path in paths
                 if path.resolve() != this and _OLD_TURN_PATH.search(path.read_text(encoding="utf-8", errors="replace"))]
    assert not offenders
