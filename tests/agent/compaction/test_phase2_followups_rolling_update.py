"""The turn decision keeps working in a process that started before ``hermes update``.

Agent construction loads ``turn_state``, ``host_views``, ``host_defaults`` and ``protocols``; ``turn.admission`` loads
later, on the first reply. A process that outlived an update therefore holds the older copies of the first four while
the new ``admission`` loads from disk, and ``admission`` may ask them only for names every older copy has. The
``CompactionTurnState`` accessor lives in its own leaf (``turn_state_access``), which did not exist at boot and so is
never cached.

Each case runs in a fresh interpreter: it boots the agent, swaps each warm module for one that exposes only the names
an older copy has, drops the new leaf from the cache, then drives the first reply's calls through the freshly loaded
``admission``.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

# Names this release added to the modules agent construction already loaded.
ADDED_TO_WARM_MODULES = {
    "agent.compaction.host_views": (
        "AuxContextFlag", "DelegateDepthBound", "HeartbeatFlag", "IdleCompactFlag", "InPlaceFlag", "LockRefreshFlag",
        "MaxAttemptsFlag", "NativeThresholdFlag", "PromptCacheClockBound", "assemble_compaction_config",
        "prompt_cache_event"),
    "agent.compaction.host_defaults": (
        "AttemptInPlaceSlot", "AttemptRecordedSlot", "CompactionConfig", "CompactionInPlaceSlot", "CompactionTurnState",
        "assemble_compaction_config", "attempt_in_place", "attempt_recorded", "compacted_in_place", "turn_state_of"),
    "agent.compaction.protocols": ("AnthropicKeyHolder", "MainKeyHolder", "live_main_credential"),
    "agent.compaction.stubs": ("prompt_cache_event", "turn_state_of"),
    "agent.compaction.transcript_anchors": ("attempt_in_place", "attempt_recorded", "compacted_in_place"),
    "agent.compaction.summary": ("agent_api_mode", "agent_base_url", "agent_provider", "live_main_credential"),
    "agent.compaction.ui.display": ("MANUAL_EDGES_OWNER_KEY",),
    # The accessor was briefly a name on ``turn_state``; no released copy of that module has it.
    "agent.compaction.turn_state": ("turn_state_of", "TurnStateHolder"),
}


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=REPO, capture_output=True, text=True,
                          check=False, timeout=180)


def test_first_reply_loads_admission_beside_older_warm_modules(tmp_path):
    proc = _run(f"""
        import os, sys
        os.environ["HERMES_HOME"] = {str(tmp_path)!r}
        import run_agent  # agent construction's imports: the warm modules
        assert "agent.compaction.turn.admission" not in sys.modules
        import types
        for name, added in {ADDED_TO_WARM_MODULES!r}.items():
            # The older copy's surface: the same module minus this release's names. Its functions keep their own
            # globals, as the older copy's functions do.
            older = types.ModuleType(name)
            older.__dict__.update({{k: v for k, v in vars(sys.modules[name]).items() if k not in added}})
            sys.modules[name] = older
            parent, _, leaf = name.rpartition(".")
            setattr(sys.modules[parent], leaf, older)
        sys.modules.pop("agent.compaction.turn_state_access", None)  # did not exist at boot

        from types import SimpleNamespace
        from agent.compaction.turn import admission
        host = SimpleNamespace(max_compression_attempts=5)
        state = admission.compaction_turn_state(host)
        state.note_overflow_progress()  # an ordinary accepted reply
        assert admission.compaction_turn_state(host) is state
        assert admission.compaction_config(host).max_compression_attempts == 5
        print("ok")
    """)
    assert proc.returncode == 0 and proc.stdout.strip().endswith("ok"), proc.stderr[-3000:]
