"""The ``modes``/``persistence``/``ui`` regroup keeps processes that started before ``hermes update`` working.

Each case runs in a fresh interpreter: a canary process imported the old ``agent.compaction.*`` paths, so
its shims must resolve without the compat finder, and the moved modules must reuse the process-wide state
and class identities an already-loaded old copy holds.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

SHIMMED = {
    "agent.compaction.agent_init_compression_notice": "agent.compaction.ui.init_notice",
    "agent.compaction.compaction_display": "agent.compaction.ui.display",
    "agent.compaction.compaction_events": "agent.compaction.ui.events",
    "agent.compaction.compression_lock_attestation": "agent.compaction.persistence.lock_attestation",
    "agent.compaction.context_breakdown": "agent.compaction.ui.breakdown",
    "agent.compaction.conversation_compression_archive": "agent.compaction.persistence.archive",
    "agent.compaction.conversation_compression_checkpoint": "agent.compaction.persistence.checkpoint",
    "agent.compaction.conversation_compression_deadline": "agent.compaction.persistence.deadline",
    "agent.compaction.conversation_compression_manual": "agent.compaction.modes.manual",
    "agent.compaction.conversation_compression_store": "agent.compaction.persistence.store",
    "agent.compaction.conversation_compression_watermark": "agent.compaction.persistence.watermark",
    "agent.compaction.manual_compression_feedback": "agent.compaction.ui.manual_feedback",
    "agent.compaction.native_compaction": "agent.compaction.modes.native",
    "agent.compaction.prepared_compaction": "agent.compaction.modes.prepared",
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


def test_import_agent_compaction_stays_isolated_from_the_orchestrators() -> None:
    _run("""
        import sys
        import agent.compaction
        import agent.compaction.modes, agent.compaction.persistence, agent.compaction.ui
        assert "agent.context_compressor" not in sys.modules
        assert "agent.conversation_compression" not in sys.modules
    """)


# (old path a canary loaded, new path, process-wide state or class it must reuse)
REUSED = [
    ("agent.compaction.prepared_compaction", "agent.compaction.modes.prepared", "_slots"),
    ("agent.compaction.prepared_compaction", "agent.compaction.modes.prepared", "PreparedCompaction"),
    ("agent.compaction.conversation_compression_deadline", "agent.compaction.persistence.deadline", "_fence_clock"),
    ("agent.compaction.compression_lock_attestation", "agent.compaction.persistence.lock_attestation",
     "deferred_session"),
    ("agent.compaction.compression_lock_attestation", "agent.compaction.persistence.lock_attestation",
     "_IN_PLACE_FENCED"),
    ("agent.compaction.conversation_compression_fence", "agent.compaction.persistence.fence",
     "CompressionCommitFence"),
    ("agent.compaction.manual_compression_feedback", "agent.compaction.ui.manual_feedback", "CompressionOutcome"),
]


@pytest.mark.parametrize(("old", "new", "name"), REUSED)
def test_moved_module_reuses_state_a_pre_update_copy_loaded(old: str, new: str, name: str) -> None:
    _run(f"""
        import importlib, importlib.util, sys
        new_spec = importlib.util.find_spec({new!r})
        old_spec = importlib.util.spec_from_file_location({old!r}, new_spec.origin)
        old_mod = importlib.util.module_from_spec(old_spec)
        sys.modules[{old!r}] = old_mod
        old_spec.loader.exec_module(old_mod)
        new_mod = importlib.import_module({new!r})
        assert new_mod is not old_mod
        assert getattr(new_mod, {name!r}) is getattr(old_mod, {name!r}), {name!r}
    """)
