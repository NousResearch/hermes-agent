"""Rolling update into modules a running process already holds (no mocks).

A process that outlives ``hermes update`` keeps the copies of ``agent.compaction.anchors`` and
``agent.compaction.media`` it loaded before the update; those copies have none of the helpers folded in
since. Each probe below builds that process state in a fresh interpreter (the real modules with their
re-exports removed, exactly what the previous release cached), then reaches the moved helpers the way a
pre-update caller does: through every old module path, and through freshly loaded in-repo callers.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

# Old path -> the names pre-update callers import from it.
_TRANSCRIPT = ("conversation_history_after_compression", "_ensure_compressed_has_user_turn", "_stamp_scoped_twins",
               "_ensure_compressed_keeps_last_assistant_reply", "_reply_turn_start_candidates",
               "_continuation_marker_outcome")
_USAGE = ("capture_usage_anchor", "set_usage_anchor", "anchored_context_tokens", "anchored_reading",
          "repriced_usage_anchor", "restore_usage_anchor", "persisted_anchor_tokens", "unpriced_delta", "UsageAnchor")
_PIN = ("warn_once_on_pin_disagreement", "configured_context_length_for_runtime", "agent_context_suffix",
        "context_window_suffix", "is_context_pinned", "is_fallback_context_length")
_IMAGE = ("current_image_token_cost", "bind_image_token_cost", "calibrate_from_usage", "image_cost_context",
          "learned_image_token_cost", "DEFAULT_IMAGE_TOKEN_COST")
OLD_PATHS = {
    "agent.compaction.conversation_compression_reply_anchor": _TRANSCRIPT,
    "agent.conversation_compression_reply_anchor": _TRANSCRIPT,
    "agent.compaction.usage_anchor": _USAGE,
    "agent.usage_anchor": _USAGE,
    "agent.compaction.context_pin": _PIN,
    "agent.context_pin": _PIN,
    "agent.compaction.image_token_cost": _IMAGE,
    "agent.image_token_cost": _IMAGE,
}

# Pre-update anchors/media as the previous release cached them: loaded, minus the re-exports.
_STALE_DESTINATIONS = """
    import sys
    import agent.compaction.anchors as stale_anchors, agent.compaction.media as stale_media
    for stale in (stale_anchors, stale_media):
        del stale.__getattr__, stale._REEXPORTS
    assert not hasattr(stale_anchors, "set_usage_anchor") and not hasattr(stale_media, "current_image_token_cost")
"""


def _run(body: str) -> None:
    probe = textwrap.dedent(_STALE_DESTINATIONS) + textwrap.dedent(body)
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


@pytest.mark.parametrize("old", sorted(OLD_PATHS))
def test_old_path_resolves_every_moved_name_with_stale_destinations_cached(old: str) -> None:
    """The shim at the old path loads a module no earlier release had, never the stale cached one."""
    _run(f"""
        import importlib
        module = importlib.import_module({old!r})
        assert module is not stale_anchors and module is not stale_media
        missing = [name for name in {OLD_PATHS[old]!r} if not hasattr(module, name)]
        assert not missing, missing
        print("ok")
    """)


def test_old_user_turn_anchor_path_resolves_through_the_finder() -> None:
    """``conversation_compression_anchors`` has no shim (no release imports it lazily); the finder maps it."""
    _run("""
        from hermes_agent.compat import install
        install()
        from agent.compaction.conversation_compression_anchors import (
            _ensure_compressed_has_user_turn, conversation_history_after_compression,
        )
        print("ok")
    """)


def test_freshly_loaded_callers_work_with_stale_destinations_cached() -> None:
    """Callers first loaded after the update import the moved helpers from their own modules."""
    _run("""
        from agent.conversation_compression import _ensure_compressed_keeps_last_assistant_reply
        from agent.model_metadata import estimate_messages_tokens_rough
        import agent.compaction.assembly, agent.turn_usage, agent.agent_runtime_helpers
        import gateway.session_mutation_model, gateway.session_tui_reads, gateway.run_turn_hygiene
        from agent.compaction.context_accounting import configured_context_length_for_runtime
        assert estimate_messages_tokens_rough([{"role": "user", "content": "hello there"}]) > 0
        follower = {"role": "user", "content": "and next?"}
        original = [{"role": "user", "content": "old q " * 80}, {"role": "assistant", "content": "old a " * 80},
                    {"role": "user", "content": "inspect"}, {"role": "assistant", "content": "the reply"}, follower]
        compressed = [{"role": "user", "content": "[Recent Summary]\\n\\nEarlier turns."}, dict(follower)]
        assert _ensure_compressed_keeps_last_assistant_reply(original, compressed) is not None
        assert [m["content"] for m in compressed if m["role"] == "assistant"] == ["the reply"]
        print("ok")
    """)
