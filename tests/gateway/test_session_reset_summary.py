"""Behavior contract for compaction-summary continuity across a session reset."""

from unittest.mock import patch

from agent.context_compressor import SUMMARY_PREFIX, _SUMMARY_END_MARKER
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from gateway.session_recovery import trim_reset_seed
from hermes_state import SessionDB


def _store(tmp_path):
    with patch("gateway.session.SessionStore._ensure_loaded"):
        store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    store._db = SessionDB(db_path=tmp_path / "state.db")
    # v0.23.4: session rows are created through the storage interface beside the pinned store;
    # a bare SessionDB pin has none, so give it the Persistence handle on the same state.db.
    from persistence_assembly import open_persistence, profile_scope
    persistence = open_persistence(profile_scope(home=tmp_path))
    store._persistence_beside = lambda pinned: persistence
    store._loaded = True
    return store


def _source():
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="reset-summary-chat",
        chat_type="dm",
        user_id="reset-summary-user",
    )


def test_session_reset_seeds_latest_parent_compaction_summary(tmp_path):
    store = _store(tmp_path)
    parent = store.get_or_create_session(_source())
    older = SUMMARY_PREFIX + "\n\nolder compacted context"
    latest = SUMMARY_PREFIX + "\n\nlatest compacted context"
    store._db.append_message(parent.session_id, "user", older, _compressed_summary=True)
    store._db.append_message(parent.session_id, "assistant", latest, _compressed_summary=True)

    child = store.reset_session(parent.session_key)

    messages = store._db.get_messages(child.session_id, include_inactive=True)
    assert len(messages) == 1
    assert messages[0]["role"] == "assistant"
    assert messages[0]["content"] == latest
    assert messages[0]["_compressed_summary"] is True
    assert messages[0]["content"].startswith("[CONTEXT COMPACTION — REFERENCE ONLY]")
    assert "Respond ONLY to the latest user message that appears AFTER this summary" in messages[0]["content"]
    store._db.close()


def test_session_reset_without_parent_summary_starts_empty(tmp_path):
    store = _store(tmp_path)
    parent = store.get_or_create_session(_source())

    child = store.reset_session(parent.session_key)

    assert store._db.get_messages(child.session_id, include_inactive=True) == []
    store._db.close()


def _synthetic_long_summary() -> str:
    """A >12000-char compaction summary covering every section type the reset trimmer handles."""
    user_body = "\n".join(
        f"> message {i:03d}: " + ("user-text-" * 20) for i in range(80)
    )
    completed = "\n".join(f"{i}. completed action {i} " + ("do-" * 15) for i in range(40))
    session_log = "\n".join(f"- log {i} " + ("detail-" * 20) for i in range(40))
    errors = "\n".join(f"- error {i} " + ("fix-" * 10) for i in range(20))
    resolved = "\n".join(f"- Q{i}: answered " + ("ans-" * 10) for i in range(20))
    pruned = "\n".join(f"[SKILL_PRUNED: skill-{i}]" for i in range(20))
    text = "\n".join((
        SUMMARY_PREFIX,
        "",
        "## Historical Task Snapshot",
        "User asked: 'do the thing'",
        "",
        "## Goal",
        "Ship the feature.",
        "",
        "## Completed Actions",
        completed,
        "",
        "## Active State",
        "Working on the feature; tests running.",
        "",
        "## Errors & Fixes",
        errors,
        "",
        "## Resolved Questions",
        resolved,
        "",
        "## Detailed Session Log (oldest first)",
        session_log,
        "",
        "## Pruned Skills",
        pruned,
        "",
        "## User Messages (verbatim, newest first)",
        user_body,
        "",
        "## Context Recovery",
        "The compacted messages remain in session history. Use session_search.",
        "",
        "## Skill Safety Rule",
        "Reload pruned skills with skill_view before using them.",
        "",
        _SUMMARY_END_MARKER,
        "",
        "TAIL TEXT THAT MUST STAY VERBATIM",
        "second tail line",
    ))
    assert len(text) > 12000
    return text


def _section_body(text: str, heading_prefix: str) -> str:
    start = text.index(heading_prefix)
    rest = text[start:]
    _, _, body = rest.partition("\n")
    cut_at = len(body)
    for sep in ("\n## ", "\n--- END OF CONTEXT SUMMARY"):
        idx = body.find(sep)
        if idx >= 0:
            cut_at = min(cut_at, idx)
    return body[:cut_at]


def test_trim_reset_seed_drops_bulky_sections_and_keeps_tail():
    original = _synthetic_long_summary()
    result = trim_reset_seed(original)

    assert result != original
    assert len(result) < len(original)
    for dropped in (
        "## Completed Actions",
        "## Errors & Fixes",
        "## Resolved Questions",
        "## Detailed Session Log",
        "## Pruned Skills",
    ):
        assert dropped not in result
    for kept in (
        "## Goal",
        "## Active State",
        "## Context Recovery",
        "## Skill Safety Rule",
        "## User Messages (verbatim",
        "## Trimmed On Reset",
    ):
        assert kept in result
    user_body = _section_body(result, "## User Messages (verbatim")
    assert len(user_body) <= 2600
    assert "> …(older messages trimmed on reset)" in user_body
    marker_at = original.index(_SUMMARY_END_MARKER)
    assert result[result.index(_SUMMARY_END_MARKER):] == original[marker_at:]


def test_session_reset_seeds_trimmed_long_parent_summary(tmp_path):
    store = _store(tmp_path)
    parent = store.get_or_create_session(_source())
    original = _synthetic_long_summary()
    store._db.append_message(parent.session_id, "assistant", original, _compressed_summary=True)

    child = store.reset_session(parent.session_key)

    messages = store._db.get_messages(child.session_id, include_inactive=True)
    assert len(messages) == 1
    assert messages[0]["content"] == trim_reset_seed(original)
    store._db.close()
