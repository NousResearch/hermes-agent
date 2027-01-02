"""A durable (gateway-stopped) profile rename rekeys the legacy sessions.json routing mirror.

Regression for #157580: ``_migrate_profile_identity`` rekeyed ``state.db`` but never touched
``sessions/sessions.json``, so the next gateway boot re-imported ``agent:<old>:*`` keys from the
mirror (one "no resolvable home" warning per key) and ``migrate-identity`` then collided with
its own rekeyed copies.
"""
import json
from pathlib import Path

import pytest

from hermes_cli.profile_identity import _migrate_profile_identity, _rekey_sessions_json_mirror
from persistence_assembly import open_persistence, profile_scope


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope(home=home), eager=True):
        pass
    return home


def _write_mirror(sessions_dir, entries):
    sessions_dir.mkdir(exist_ok=True)
    mirror = sessions_dir / "sessions.json"
    mirror.write_text(json.dumps({"_README": "metadata", **entries}), encoding="utf-8")
    return mirror


def _entry(session_key, session_id, profile, transport=None):
    entry = {
        "session_key": session_key,
        "session_id": session_id,
        "created_at": "2026-11-18T00:00:00",
        "updated_at": "2026-11-18T00:00:00",
        "origin": {"platform": "telegram", "chat_id": "chatA", "profile": profile},
    }
    if transport is not None:
        entry["transport_profile"] = transport
    return entry


@pytest.mark.parametrize("custom_dir", [False, True])
def test_durable_rename_rekeys_sessions_json_mirror(root, custom_dir, monkeypatch):
    from gateway.config import load_gateway_config
    from gateway.session import SessionStore

    (root / "profiles" / "beta").mkdir(parents=True)
    if custom_dir:
        (root / "gateway.json").write_text(
            json.dumps({"sessions_dir": str(root / "custom")}), encoding="utf-8")
    config = load_gateway_config()
    assert config.sessions_dir == root / ("custom" if custom_dir else "sessions")
    scope = str(config.sessions_dir.resolve())
    old = "agent:alpha:telegram:dm:chatA"
    entry = _entry(old, "sid-1", "alpha", transport="alpha-bot")
    with open_persistence(profile_scope(home=root)) as store:
        store.routing.upsert_routing_entry(old, json.dumps(entry), routing_scope=scope)
    mirror = _write_mirror(config.sessions_dir, {
        old: entry,
        "agent:main:telegram:dm:root": _entry(
            "agent:main:telegram:dm:root", "sid-0", "default"),
    })

    with monkeypatch.context() as caller:
        # A named profile can invoke the retry; routing still belongs to the root gateway.
        caller.setenv("HERMES_HOME", str(root / "profiles" / "beta"))
        assert _migrate_profile_identity("alpha", "beta", False) is True

    data = json.loads(mirror.read_text(encoding="utf-8"))
    assert set(data) == {"_README", "agent:beta:telegram:dm:chatA", "agent:main:telegram:dm:root"}
    moved = data["agent:beta:telegram:dm:chatA"]
    assert moved["session_key"] == "agent:beta:telegram:dm:chatA"
    assert moved["session_id"] == "sid-1"
    assert moved["origin"]["profile"] == "beta"
    # transport_profile names the receiving bot, not the runtime profile: it stays.
    assert moved["transport_profile"] == "alpha-bot"
    # Bystander (default profile) entry untouched.
    assert data["agent:main:telegram:dm:root"]["origin"]["profile"] == "default"
    with open_persistence(profile_scope(home=root)) as check:
        assert set(check.routing.load_routing_entries(routing_scope=scope)) == {
            "agent:beta:telegram:dm:chatA"}

    live = SessionStore(config.sessions_dir, config)
    try:
        live._ensure_loaded()
        assert old not in live._entries
        assert live._entries["agent:beta:telegram:dm:chatA"].session_id == "sid-1"
        assert live.rekey_profile_routing("alpha", "beta") == 0
    finally:
        live.close_all_db_handles()


def test_durable_rename_drops_mirror_copy_when_new_key_already_present(root):
    """An already-migrated mirror copy wins; the stale old-namespace copy is dropped, never
    overwriting the current entry (the rekeyed DB is authoritative)."""
    mirror = _write_mirror(root / "sessions", {
        "agent:alpha:telegram:dm:chatA": _entry("agent:alpha:telegram:dm:chatA", "sid-old", "alpha"),
        "agent:beta:telegram:dm:chatA": _entry("agent:beta:telegram:dm:chatA", "sid-new", "beta"),
    })

    assert _rekey_sessions_json_mirror(root, "alpha", "beta") is True

    data = json.loads(mirror.read_text(encoding="utf-8"))
    assert set(data) == {"_README", "agent:beta:telegram:dm:chatA"}
    assert data["agent:beta:telegram:dm:chatA"]["session_id"] == "sid-new"


def test_durable_rename_rekeys_the_marked_main_namespace(root):
    """A profile literally named ``main`` lives in the ``agent:main~`` namespace, not the
    default profile's ``agent:main`` one — only the marked keys move."""
    mirror = _write_mirror(root / "sessions", {
        "agent:main~:telegram:dm:named": _entry("agent:main~:telegram:dm:named", "sid-1", "main"),
        "agent:main:telegram:dm:root": _entry("agent:main:telegram:dm:root", "sid-0", "default"),
    })

    assert _rekey_sessions_json_mirror(root, "main", "renamed") is True

    data = json.loads(mirror.read_text(encoding="utf-8"))
    assert set(data) == {"_README", "agent:renamed:telegram:dm:named", "agent:main:telegram:dm:root"}
    assert data["agent:renamed:telegram:dm:named"]["origin"]["profile"] == "renamed"


@pytest.mark.parametrize("failed_step", ["_migrate_checkpoint_identity", "_migrate_kanban_board_owners"])
def test_pending_non_routing_step_still_rekeys_mirror(root, monkeypatch, failed_step):
    from hermes_cli import profile_identity

    monkeypatch.setattr(profile_identity, failed_step, lambda old, new: False)
    old = "agent:alpha:telegram:dm:chatA"
    new = "agent:beta:telegram:dm:chatA"
    entry = _entry(old, "sid-1", "alpha")
    mirror = _write_mirror(root / "sessions", {old: entry})
    scope = str(mirror.parent)
    with open_persistence(profile_scope(home=root)) as store:
        store.routing.upsert_routing_entry(old, json.dumps(entry), routing_scope=scope)

    assert _migrate_profile_identity("alpha", "beta", False) is False
    with open_persistence(profile_scope(home=root)) as store:
        assert set(store.routing.load_routing_entries(routing_scope=scope)) == {new}
    assert set(json.loads(mirror.read_bytes())) == {"_README", new}


def test_root_routing_collision_preserves_mirror(root):
    old = "agent:alpha:telegram:dm:chatA"
    new = "agent:beta:telegram:dm:chatA"
    mirror = _write_mirror(root / "sessions", {old: _entry(old, "sid-1", "alpha")})
    before = mirror.read_bytes()
    with open_persistence(profile_scope(home=root)) as store:
        for key in (old, new):
            store.routing.upsert_routing_entry(
                key, json.dumps({"session_key": key}), routing_scope=str(mirror.parent))

    assert _migrate_profile_identity("alpha", "beta", False) is False
    assert mirror.read_bytes() == before


def test_same_name_retry_preserves_mirror(root):
    from hermes_cli.profile_identity import migrate_profile_identity

    (root / "profiles" / "alpha").mkdir(parents=True)
    key = "agent:alpha:telegram:dm:chatA"
    mirror = _write_mirror(root / "sessions", {key: _entry(key, "sid-1", "alpha")})
    before = mirror.read_bytes()

    assert migrate_profile_identity("Alpha", "alpha") is True
    assert mirror.read_bytes() == before


def test_durable_rename_without_mirror_is_a_noop(root):
    assert _migrate_profile_identity("alpha", "beta", False) is True
    assert not (root / "sessions" / "sessions.json").exists()


def test_unreadable_mirror_reports_the_rename_as_pending(root, capsys):
    mirror = _write_mirror(root / "sessions", {})
    mirror.write_text("{not json", encoding="utf-8")

    assert _migrate_profile_identity("alpha", "beta", False) is False
    assert "sessions.json routing mirror could not be rekeyed" in capsys.readouterr().err
