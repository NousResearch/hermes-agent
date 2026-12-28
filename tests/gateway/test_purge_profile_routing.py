"""In-memory routing purge for `hermes profile delete`.

The routing index lives in ``SessionStore._entries`` and is written back periodically, so a durable
DB delete made anywhere else is undone by this process's next save — the store has to drop its own
copy, and the drop has to be persisted, or a deleted profile's chats keep resolving to it. This is
the delete-side sibling of the rename rekey in #111926.
"""

from __future__ import annotations


def _make_store(tmp_path):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(exist_ok=True)
    store = SessionStore(
        sessions_dir,
        GatewayConfig(sessions_dir=sessions_dir, write_sessions_json=False,
                      multiplex_profiles=True),
    )
    store._ensure_loaded()
    return store


def _entry(session_key, chat_id, profile):
    from gateway.session import SessionEntry, SessionSource, Platform
    from gateway.session_lifecycle import _now
    now = _now()
    return SessionEntry(
        session_key=session_key, session_id=f"sid-{chat_id}",
        platform=Platform.MATTERMOST, chat_type="dm", created_at=now, updated_at=now,
        origin=SessionSource(platform=Platform.MATTERMOST, chat_id=chat_id, profile=profile),
    )


def test_purges_deleted_namespace_and_persists_the_drop(tmp_path):
    store = _make_store(tmp_path)
    with store._lock:
        store._entries["agent:gone:mattermost:dm:chatA"] = _entry(
            "agent:gone:mattermost:dm:chatA", "chatA", "gone")
        store._entries["agent:keepme:mattermost:dm:chatB"] = _entry(
            "agent:keepme:mattermost:dm:chatB", "chatB", "keepme")
    store._save()

    dropped = store.purge_profile_routing("gone")

    assert dropped == 1
    assert "agent:gone:mattermost:dm:chatA" not in store._entries
    assert "agent:keepme:mattermost:dm:chatB" in store._entries
    # The drop is durable: a store reloading the same home must not resurrect the deleted profile.
    reloaded = _make_store(tmp_path)
    assert "agent:gone:mattermost:dm:chatA" not in reloaded._entries
    assert "agent:keepme:mattermost:dm:chatB" in reloaded._entries


def test_namespace_scoped_and_idempotent(tmp_path):
    store = _make_store(tmp_path)
    with store._lock:
        store._entries["agent:foo_bar:mattermost:dm:chatA"] = _entry(
            "agent:foo_bar:mattermost:dm:chatA", "chatA", "foo_bar")
        store._entries["agent:fooXbar:mattermost:dm:chatB"] = _entry(
            "agent:fooXbar:mattermost:dm:chatB", "chatB", "fooXbar")

    assert store.purge_profile_routing("foo_bar") == 1
    assert store.purge_profile_routing("foo_bar") == 0

    assert "agent:foo_bar:mattermost:dm:chatA" not in store._entries
    assert "agent:fooXbar:mattermost:dm:chatB" in store._entries


def test_a_profile_named_main_owns_its_marked_namespace_not_the_default_agents(tmp_path):
    """The gateway keys a profile named ``main`` as ``agent:main~:`` (``agent:main:`` is the default
    agent's), so renaming or deleting it moves or drops its chats and never the default agent's."""
    store = _make_store(tmp_path)
    default_key, main_key = "agent:main:mattermost:dm:chatA", "agent:main~:mattermost:dm:chatA"
    with store._lock:
        store._entries[default_key] = _entry(default_key, "chatA", "default")
        store._entries[main_key] = _entry(main_key, "chatA", "main")

    assert store.rekey_profile_routing("main", "bob") == 1
    assert set(store._entries) == {default_key, "agent:bob:mattermost:dm:chatA"}
    assert store.rekey_profile_routing("bob", "main") == 1
    assert store.purge_profile_routing("main") == 1
    assert set(store._entries) == {default_key}
