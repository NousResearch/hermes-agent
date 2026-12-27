"""The ``agent.compaction.turn`` regroup keeps processes that started before ``hermes update`` working.

Each case runs in a fresh interpreter: a canary process imports some old ``agent.compaction.*`` turn
paths lazily from code it had already loaded, so their shims must resolve without the compat finder;
the other old paths resolve through the finder, and ``import agent.compaction`` stays light.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

# Old paths a canary imports lazily (required_names.py), and the older agent.* shims forwarding here.
SHIMMED = {
    "agent.compaction.compression_automation": "agent.compaction.turn.automation",
    "agent.compaction.session_host": "agent.compaction.turn.session_host",
    "agent.compaction.turn_context_compaction": "agent.compaction.turn.context_compaction",
    "agent.compaction.turn_preflight": "agent.compaction.turn.preflight",
    "agent.compression_automation": "agent.compaction.turn.automation",
    "agent.turn_context_compaction": "agent.compaction.turn.context_compaction",
    "agent.turn_preflight": "agent.compaction.turn.preflight",
    "agent.turn_preflight_gate": "agent.compaction.turn.preflight_gate",
}

# Old paths only ever imported at module top level: the compat finder (moves.py) covers them.
FINDER_ONLY = {
    "agent.compaction.compression_facade": "agent.compaction.turn.facade",
    "agent.compaction.runtime_session_compression": "agent.compaction.turn.runtime_session",
    "agent.compaction.turn_compaction_guard": "agent.compaction.turn.compaction_guard",
    "agent.compaction.turn_preflight_gate": "agent.compaction.turn.preflight_gate",
}


def _run(code: str) -> None:
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=REPO, capture_output=True,
                          text=True, check=False, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize(("old", "new"), sorted(SHIMMED.items()))
def test_canary_path_shim_resolves_without_the_compat_finder(old: str, new: str) -> None:
    _run(f"""
        import importlib, sys
        assert "hermes_agent.compat" not in sys.modules
        old = importlib.import_module({old!r})
        assert old is importlib.import_module({new!r})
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


def test_import_agent_compaction_stays_isolated_from_the_orchestrators() -> None:
    _run("""
        import sys
        import agent.compaction
        import agent.compaction.turn
        assert "agent.context_compressor" not in sys.modules
        assert "agent.conversation_compression" not in sys.modules
        assert not [name for name in sys.modules if name.startswith("agent.compaction.turn.")]
    """)
