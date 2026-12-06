"""In-memory routing rekey for `hermes profile rename`.

The routing index lives in ``SessionStore._entries`` and is written back periodically, so a durable
DB rewrite alone is clobbered — the live store must rekey its in-memory copy too. This is why a
renamed profile's old namespace kept resurfacing until the gateway restarted.
"""
from __future__ import annotations


def _make_store(tmp_path):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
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


def test_rekeys_old_namespace_and_origin_profile(tmp_path):
    store = _make_store(tmp_path)
    with store._lock:
        store._entries["agent:oldname:mattermost:dm:chatA"] = _entry(
            "agent:oldname:mattermost:dm:chatA", "chatA", "oldname")
        store._entries["agent:keepme:mattermost:dm:chatB"] = _entry(
            "agent:keepme:mattermost:dm:chatB", "chatB", "keepme")

    moved = store.rekey_profile_routing("oldname", "newname")
    assert moved == 1

    assert "agent:oldname:mattermost:dm:chatA" not in store._entries
    new_entry = store._entries["agent:newname:mattermost:dm:chatA"]
    assert new_entry.session_key == "agent:newname:mattermost:dm:chatA"
    assert new_entry.origin.profile == "newname"
    # Bystander namespace untouched.
    assert store._entries["agent:keepme:mattermost:dm:chatB"].origin.profile == "keepme"


def test_renaming_profile_named_main_moves_its_own_namespace_not_the_default(tmp_path):
    from gateway.session import _session_key_namespace
    store = _make_store(tmp_path)
    default_key = f"{_session_key_namespace(None)}:feishu:dm:chatA"
    main_key = f"{_session_key_namespace('main')}:feishu:dm:chatB"
    with store._lock:
        store._entries[default_key] = _entry(default_key, "chatA", None)
        store._entries[main_key] = _entry(main_key, "chatB", "main")

    assert store.rekey_profile_routing("main", "work") == 1

    assert default_key in store._entries
    assert main_key not in store._entries
    assert f"{_session_key_namespace('work')}:feishu:dm:chatB" in store._entries


def test_does_not_overwrite_existing_new_namespace_key(tmp_path):
    store = _make_store(tmp_path)
    with store._lock:
        store._entries["agent:oldname:mattermost:dm:chatA"] = _entry(
            "agent:oldname:mattermost:dm:chatA", "chatA", "oldname")
        # A collision on the target key (should not happen in practice) is left alone.
        store._entries["agent:newname:mattermost:dm:chatA"] = _entry(
            "agent:newname:mattermost:dm:chatA", "chatA", "newname")

    import pytest
    with pytest.raises(ValueError, match="routing collision"):
        store.rekey_profile_routing("oldname", "newname")
    assert "agent:oldname:mattermost:dm:chatA" in store._entries
    assert "agent:newname:mattermost:dm:chatA" in store._entries
