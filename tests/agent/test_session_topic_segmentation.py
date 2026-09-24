"""Production lifecycle coverage for opt-in session topic segmentation."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.session_topics import (
    TOPIC_SESSION_CONFIG_KEY,
    initialize_topic_segmentation,
    match_existing_topic,
    merge_topic_prompt_context,
    parse_topic_signal,
    prepare_topic_turn,
    process_turn_topic,
    refresh_topic_segmentation,
)


@pytest.fixture
def db(tmp_path: Path):
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(home=tmp_path), eager=True)
    from tests.fixtures.storage_seed import seed_session

    seed_session(store, "session", "test")
    yield store
    store.close()


def _conversations(store, session_id: str, *, include_row_ids=True, **kwargs):
    """`get_messages_as_conversation` shape via the repository protocol."""
    from persistence.conversation.messages import ConversationRequest

    rows = store.messages.read_conversation(
        session_id, ConversationRequest(include_row_ids=include_row_ids, **kwargs))
    return [row.as_openai_message() for row in rows]


def _agent(db, *, enabled: bool = True, session_id: str = "session"):
    return SimpleNamespace(
        persistence=db,
        _session_db=db,
        session_id=session_id,
        _topic_segmentation_enabled=enabled,
        _topic_segmentation_default=enabled,
        _active_topic_id=None,
        _persist_user_message_idx=None,
        _active_session_turn_lease_holder=None,
        _session_init_model_config={},
        context_compressor=SimpleNamespace(),
    )


def _append(store, session_id, role, content, *, topic_id=None):
    from persistence.conversation.messages import NewMessage

    return store.messages.append(session_id, NewMessage(
        role=role, content=content, topic_id=topic_id))


def test_fresh_schema_and_legacy_column_reconciliation(tmp_path: Path):
    import persistence_assembly

    scope = persistence_assembly.profile_scope(home=tmp_path)
    state_db = Path(scope.hermes_home_key) / "state.db"
    original = persistence_assembly.open_persistence(scope, eager=True)
    original.close()
    conn = sqlite3.connect(state_db)
    conn.executescript(
        """
        DROP INDEX IF EXISTS idx_messages_topic_active;
        DROP INDEX IF EXISTS idx_session_topics_conversation;
        DROP TABLE IF EXISTS session_topics;
        """
    )
    conn.execute("ALTER TABLE messages DROP COLUMN topic_id")
    conn.commit()
    conn.close()

    store = persistence_assembly.open_persistence(scope, eager=True)
    try:
        with sqlite3.connect(state_db) as check:
            tables = {row[0] for row in check.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )}
            columns = {row[1] for row in check.execute("PRAGMA table_info(messages)")}
        assert "session_topics" in tables
        assert "topic_id" in columns
    finally:
        store.close()


def test_parse_and_conservative_topic_matching():
    assert parse_topic_signal("answer\nTOPIC: Git Merge") == "Git Merge"
    assert parse_topic_signal("TOPIC:\n") is None
    assert parse_topic_signal("TOPIC: old\nbody\nTOPIC: final") == "final"
    topics = [{"id": 1, "title": "git"}, {"id": 2, "title": "cooking"}]
    git_merge = match_existing_topic("git-merge", topics)
    git_exact = match_existing_topic("GIT", topics)
    assert git_merge is not None and git_merge["id"] == 1
    assert git_exact is not None and git_exact["id"] == 1
    assert match_existing_topic("deployment", topics) is None
    specific = match_existing_topic(
        "git-rebase", [{"id": 1, "title": "git"}, {"id": 2, "title": "git-rebase"}]
    )
    assert specific is not None and specific["id"] == 2


def test_initialize_respects_session_override_and_refresh(db):
    db.sessions.patch_model_config("session", {TOPIC_SESSION_CONFIG_KEY: False})
    agent = _agent(db)
    initialize_topic_segmentation(
        agent, {"session": {"topic_segmentation": {"enabled": True}}}
    )
    assert agent._topic_segmentation_enabled is False
    assert agent._session_init_model_config[TOPIC_SESSION_CONFIG_KEY] is False

    db.sessions.patch_model_config("session", {TOPIC_SESSION_CONFIG_KEY: True})
    refresh_topic_segmentation(agent)
    assert agent._topic_segmentation_enabled is True


def test_prepare_creates_topic_adopts_legacy_rows_and_filters_history(db):
    _append(db, "session", "user", "legacy question")
    _append(db, "session", "assistant", "legacy answer")
    agent = _agent(db)
    messages = _conversations(db, "session") + [
        {"role": "user", "content": "continue legacy question"}
    ]

    rebuilt, user_idx, history = prepare_topic_turn(
        agent, messages, len(messages) - 1, "continue legacy question"
    )

    topic = db.messages.get_active_topic("session")
    assert topic is not None
    assert agent._active_topic_id == topic["id"]
    assert agent.context_compressor._active_topic_id == topic["id"]
    assert rebuilt[user_idx]["_topic_id"] == topic["id"]
    assert [row["content"] for row in history] == ["legacy question", "legacy answer"]
    assert all(row["_topic_id"] == topic["id"] for row in history)


def test_process_retags_only_current_turn_and_next_turn_loads_selected_topic(db):
    first = db.messages.ensure_topic("session", "git")
    _append(db, "session", "user", "old git", topic_id=first["id"])
    _append(db, "session", "assistant", "old answer", topic_id=first["id"])
    current_id = _append(db, "session", "user", "make ramen", topic_id=first["id"])
    prefix = _conversations(db, "session", topic_id=first["id"])[:-1]
    current = {
        "role": "user", "content": "make ramen", "_row_id": int(current_id),
        "_topic_id": first["id"],
    }
    assistant = {"role": "assistant", "content": "Boil water.\nTOPIC: cooking"}
    messages = [*prefix, current, assistant]
    agent = _agent(db)
    agent._active_topic_id = first["id"]
    agent._persist_user_message_idx = len(prefix)

    process_turn_topic(agent, messages, assistant["content"])
    _append(db, "session", "assistant", assistant["content"],
            topic_id=int(assistant["_topic_id"]))

    cooking = db.messages.get_active_topic("session")
    assert cooking and cooking["title"] == "cooking"
    assert agent._active_topic_id == cooking["id"]
    assert messages[len(prefix)]["_topic_id"] == cooking["id"]
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=first["id"]
    )] == ["old git", "old answer"]
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=cooking["id"]
    )] == ["make ramen", "Boil water.\nTOPIC: cooking"]


def test_invalid_switch_is_atomic_and_title_is_untouched(db):
    topic = db.messages.ensure_topic("session", "git")
    db.sessions.set_title("session", "User chosen title")

    try:
        db.messages.activate_topic("session", topic_id=999999)
        raised = False
    except LookupError:
        raised = True
    assert raised
    active = db.messages.get_active_topic("session")
    assert active is not None and active["id"] == topic["id"]
    db.messages.activate_topic("session", title="cooking")
    assert db.sessions.get_title("session") == "User chosen title"


def test_topic_scoped_compaction_preserves_other_topic_rows_and_counters(db):
    from persistence.conversation.messages import NewMessage

    git = db.messages.ensure_topic("session", "git")
    _append(db, "session", "user", "git q", topic_id=git["id"])
    _append(db, "session", "assistant", "git a", topic_id=git["id"])
    cooking = db.messages.activate_topic("session", title="cooking")
    cooking_id = int(cooking["id"])
    _append(db, "session", "user", "cook q", topic_id=cooking_id)
    _append(db, "session", "assistant", "cook a", topic_id=cooking_id)

    result = db.messages.compact(
        "session", [NewMessage(role="user", content="git summary")],
        topic_id=git["id"])

    assert result.active_count == 3
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=git["id"]
    )] == ["git summary"]
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=cooking_id
    )] == ["cook q", "cook a"]
    session = db.sessions.get("session")
    assert session is not None and int(session.message_count) == 3


def test_topic_scoped_compaction_combines_held_coverage_with_topic_isolation(db):
    from persistence.conversation.messages import HeldCoverage, HeldMessage, NewMessage

    git = db.messages.ensure_topic("session", "git")
    git_shared_id = _append(db, "session", "user", "shared", topic_id=git["id"])
    _append(db, "session", "assistant", "unseen git", topic_id=git["id"])
    git_held_id = _append(db, "session", "user", "held git", topic_id=git["id"])
    cooking = db.messages.activate_topic("session", title="cooking")
    cooking_id = int(cooking["id"])
    _append(db, "session", "user", "shared", topic_id=cooking_id)

    result = db.messages.compact(
        "session", [NewMessage(role="user", content="git summary")],
        watermark=db.messages.active_watermark("session"),
        coverage=HeldCoverage(
            covered_ids=(git_held_id,),
            unresolved=(HeldMessage(
                role="user", content="shared", row_id=int(git_shared_id),
                persisted=True),)),
        topic_id=git["id"])

    assert result.active_count == 3
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=git["id"]
    )] == ["git summary", "unseen git"]
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=cooking_id
    )] == ["shared"]
    session = db.sessions.get("session")
    assert session is not None and int(session.message_count) == 3


def test_topics_follow_compression_lineage(db):
    topic = db.messages.ensure_topic("session", "git")
    db.sessions.end("session", "compression")
    from tests.fixtures.storage_seed import seed_session

    seed_session(db, "continuation", "test", parent_session_id="session")
    _append(db, "continuation", "user", "continued", topic_id=topic["id"])

    active = db.messages.get_active_topic("continuation")
    assert active is not None and active["id"] == topic["id"]
    assert [m["content"] for m in _conversations(
        db, "continuation", include_row_ids=False, include_lineage=True,
        topic_id=topic["id"]
    )] == ["continued"]


def test_deleting_session_removes_unreferenced_topics(db):
    db.messages.ensure_topic("session", "git")

    removed = db.sessions.delete("session", media_root=str(tmp_of(db)))
    with sqlite3.connect(str(_db_path(db))) as conn:
        assert conn.execute("SELECT COUNT(*) FROM session_topics").fetchone()[0] == 0
    assert removed


def test_deleting_compression_root_rehomes_topics_to_surviving_child(db):
    topic = db.messages.ensure_topic("session", "git")
    db.sessions.end("session", "compression")
    from tests.fixtures.storage_seed import seed_session

    seed_session(db, "continuation", "test", parent_session_id="session")
    _append(db, "continuation", "user", "continued", topic_id=topic["id"])

    db.sessions.delete("session", media_root=str(tmp_of(db)))
    active = db.messages.get_active_topic("continuation")
    assert active is not None and active["id"] == topic["id"]


def test_empty_session_cleanup_removes_topic_metadata(db):
    db.messages.ensure_topic("session", "unused")
    db.sessions.end("session", "done")

    removed = db.sessions.delete_if_empty("session", media_root=str(tmp_of(db)))
    with sqlite3.connect(str(_db_path(db))) as conn:
        assert conn.execute("SELECT COUNT(*) FROM session_topics").fetchone()[0] == 0
    assert removed


def test_cross_profile_move_remaps_topic_ids(tmp_path: Path):
    import persistence_assembly
    from tests.fixtures.storage_seed import seed_session

    source = persistence_assembly.open_persistence(
        persistence_assembly.profile_scope(home=tmp_path / "s"), eager=True)
    target = persistence_assembly.open_persistence(
        persistence_assembly.profile_scope(home=tmp_path / "t"), eager=True)
    source_repair = persistence_assembly.open_profile_repair(
        persistence_assembly.profile_scope(home=tmp_path / "s"), read_only=False)
    target_repair = persistence_assembly.open_profile_repair(
        persistence_assembly.profile_scope(home=tmp_path / "t"), read_only=False)
    try:
        seed_session(source, "moved", "test")
        topic = source.messages.ensure_topic("moved", "git")
        _append(source, "moved", "user", "status", topic_id=topic["id"])
        payload = source_repair.export_session_for_move("moved")
        assert payload is not None and payload["topics"]

        seed_session(target, "resident", "test")
        resident = target.messages.ensure_topic("resident", "unrelated")
        assert target_repair.import_moved_session(payload, profile_name="default") == "imported"

        active = target.messages.get_active_topic("moved")
        messages = _conversations(target, "moved")
        assert active is not None and active["title"] == "git"
        assert active["id"] != resident["id"]
        assert messages[0]["_topic_id"] == active["id"]
    finally:
        source.close()
        target.close()


def test_prompt_context_is_user_tail_only(db):
    db.messages.ensure_topic("session", "git")
    agent = _agent(db)
    agent._active_topic_id = db.messages.get_active_topic("session")["id"]

    merged = merge_topic_prompt_context("plugin note", agent)

    assert merged.startswith("plugin note\n\n[SESSION TOPICS")
    assert "TOPIC: <short-name>" in merged


def _db_path(store) -> Path:
    return Path(str(store.scope.hermes_home_key)) / "state.db"


def tmp_of(store) -> Path:
    return Path(str(store.scope.hermes_home_key))
