"""SQLite contracts for persistent forum names (salvaged from #51839)."""

import pytest

from persistence_assembly import open_persistence, profile_scope


def test_existing_database_reconciles_group_cache_without_dm_opt_in(tmp_path):
    store_scope = profile_scope(home=tmp_path)
    with open_persistence(store_scope, eager=True) as store:
        holder = store._bound_store().holder()
        version = holder._read_one("SELECT version FROM schema_version")[0]
        holder._execute_write(lambda conn: conn.execute("DROP TABLE telegram_group_topic_cache"))
    scope = dict(profile_name="receiving-profile", bot_id="123456", chat_id="-100123", thread_id="42")
    with open_persistence(store_scope, eager=True) as store:
        store.routing.set_telegram_group_topic_name(**scope, name="Planning")
        store.routing.set_telegram_group_topic_name(**scope, name="Renamed", source="forum_topic_edited")
        store.routing.set_telegram_group_topic_name(**scope, name="Old creation", source="creation_reply", only_if_unknown=True)
        store.routing.set_telegram_group_topic_name(**scope, name="", source="forum_topic_edited")
        assert store.routing.get_telegram_group_topic_name(**scope) == "Renamed"
        holder = store._bound_store().holder()
        assert holder._read_one("SELECT version FROM schema_version")[0] == version
        assert not holder._read_one("SELECT name FROM sqlite_master WHERE name='telegram_dm_topic_mode'")
    with open_persistence(store_scope, eager=True) as store:
        assert store.routing.get_telegram_group_topic_name(**scope) == "Renamed"
        for key, value in (("profile_name", "other"), ("bot_id", "654321"), ("chat_id", "-100999"), ("thread_id", "99")):
            assert store.routing.get_telegram_group_topic_name(**{**scope, key: value}) is None
        row = store._bound_store().holder()._read_one("SELECT source, updated_at FROM telegram_group_topic_cache")
        assert row["source"] == "forum_topic_edited"
        assert row["updated_at"] > 0


def test_group_cache_requires_explicit_namespace(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        with pytest.raises(TypeError):
            store.routing.set_telegram_group_topic_name(chat_id="-100123", thread_id="42", name="No namespace")
        with pytest.raises(ValueError, match="namespace"):
            store.routing.set_telegram_group_topic_name(profile_name="", bot_id="123456", chat_id="-100123", thread_id="42", name="Invalid")


def test_unknown_observation_is_stable_and_reply_seed_cannot_replace_rename(tmp_path):
    scope = dict(profile_name="receiver", bot_id="123456", chat_id="-100123", thread_id="42")
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        store.routing.record_telegram_group_topic_observation(**scope)
        assert store.routing.get_telegram_group_topic_name(**scope) is None
        assert store.routing.list_telegram_group_topic_names(profile_name="receiver", bot_id="123456") == [
            {"chat_id": "-100123", "thread_id": "42", "name": ""}]
        conn = store._bound_store().holder()._conn
        changes = conn.total_changes
        store.routing.record_telegram_group_topic_observation(**scope)
        assert conn.total_changes == changes
        store.routing.set_telegram_group_topic_name(**scope, name="Creation", source="creation_reply", only_if_unknown=True)
        assert store.routing.get_telegram_group_topic_name(**scope) == "Creation"
        store.routing.set_telegram_group_topic_name(**scope, name="Renamed", source="forum_topic_edited")
        changes = conn.total_changes
        store.routing.record_telegram_group_topic_observation(**scope)
        store.routing.set_telegram_group_topic_name(**scope, name="Creation", source="creation_reply", only_if_unknown=True)
        assert conn.total_changes == changes
        assert store.routing.get_telegram_group_topic_name(**scope) == "Renamed"
