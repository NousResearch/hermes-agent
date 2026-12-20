"""Cross-profile ``session_search`` reads under one process serving several profiles (#87779).

A secondary profile's turn must not read another profile's transcripts by naming it; the default
(root) profile keeps cross-profile reads so its ``@session:<profile>/<id>`` links resolve.

The exception (owner direction 2026-12-17, kanban card t_b2bc4af2): a confined tenant may read
another profile's TEAM-ROOM DISCUSSIONS — the hosted-room member session (source ``bot_room``).
Private chats stay blocked, and cross-profile browse/discovery stays blocked with or without a
room record present.
"""

import json
from pathlib import Path

import pytest

from gateway.session_policy import _ACTIVE_POLICY, SURFACES, LocalSessionPolicy
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


def _seed(home: Path, sid: str, text: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, sid, "telegram")
        seed_messages(db, sid, {"role": "user", "content": text})


def _seed_room(home: Path, sid: str, text: str) -> int:
    """Seed a hosted-room discussion record — the member session the room driver creates
    (hidden, titled ``Group: <id>``, source ``bot_room``). Returns the first message id."""
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, sid, "bot_room", title=f"Group: {sid}", hidden=True)
        return seed_messages(db, sid, {"role": "user", "content": text})[0]


@pytest.fixture
def two_profiles(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))  # the multiplexer's launch home
    eva = root / "profiles" / "eva"
    _seed(root, "s_owner", "owner secret marker")
    _seed(eva, "s_eva", "eva own marker")
    from agent import secret_scope
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    return root, eva


def _as(home: Path, launched_from: str | None = None, **kwargs) -> dict:
    """``launched_from``: the frozen launch policy's source of a canonical local session's turn."""
    token = set_hermes_home_override(home)
    policy = _ACTIVE_POLICY.set(launched_from and LocalSessionPolicy(
        source=launched_from, platform=SURFACES.get(launched_from, launched_from), cwd=str(home), model="m", toolsets=(),
        config_json="{}", request_json="{}", terminal_json="{}"))
    try:
        return json.loads(session_search(**kwargs))
    finally:
        _ACTIVE_POLICY.reset(policy)
        reset_hermes_home_override(token)


def test_secondary_profile_cannot_read_another_profile(two_profiles):
    _root, eva = two_profiles
    for kwargs in ({"profile": "default"}, {"query": "secret", "profile": "default"},
                   {"session_id": "s_owner", "profile": "default"}, {"session_id": "default/s_owner"}):
        result = _as(eva, **kwargs)
        assert result["success"] is False, kwargs
        assert "owner secret marker" not in json.dumps(result) and "default profile" in result["error"]
    # A miss no longer nudges the model towards profile=.
    miss = _as(eva, session_id="s_owner")
    assert miss["success"] is False and "profile=" not in miss["error"]


def test_secondary_profile_still_reads_itself(two_profiles):
    _root, eva = two_profiles
    for kwargs in ({"session_id": "s_eva"}, {"session_id": "s_eva", "profile": "eva"},
                   {"session_id": "eva/s_eva"}):
        result = _as(eva, **kwargs)
        assert result["success"] is True, (kwargs, result)
        assert result["messages"][0]["content"] == "eva own marker"


def test_operator_session_in_secondary_profile_keeps_cross_profile_reads(two_profiles):
    # The operator's own Desktop/TUI session: the All-profiles sidebar drags @session:<profile>/<id>
    # chips from any profile into any profile's composer.
    _root, eva = two_profiles
    for kwargs in ({"session_id": "default/s_owner"}, {"session_id": "s_owner", "profile": "default"}):
        result = _as(eva, launched_from="gui", **kwargs)
        assert result["success"] is True, (kwargs, result)
        assert result["messages"][0]["content"] == "owner secret marker"
    # An A2A peer's forwarded session is a canonical local session too, but not the operator's.
    peer = _as(eva, launched_from="a2a", session_id="default/s_owner")
    assert peer["success"] is False and "owner secret marker" not in json.dumps(peer)


def test_default_profile_keeps_cross_profile_reads(two_profiles):
    root, _eva = two_profiles
    for kwargs in ({"session_id": "s_eva", "profile": "eva"}, {"session_id": "eva/s_eva"}):
        result = _as(root, **kwargs)
        assert result["success"] is True, (kwargs, result)
        assert result["messages"][0]["content"] == "eva own marker"
    # A bare id that misses stays a miss (#106761), with the hint for the sanctioned form.
    miss = _as(root, session_id="s_eva")
    assert miss["success"] is False and "profile=" in miss["error"]


def test_standalone_secondary_profile_is_unchanged(two_profiles, monkeypatch):
    # A process launched for one profile only (no multiplexing, no routed scope) has no tenant
    # boundary to enforce: the explicit read behaves as before.
    _root, eva = two_profiles
    from agent import secret_scope
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setenv("HERMES_HOME", str(eva))
    result = json.loads(session_search(session_id="s_owner", profile="default"))
    assert result["success"] is True and result["messages"][0]["content"] == "owner secret marker"


def test_secondary_profile_reads_team_room_discussion(two_profiles):
    # Owner direction 2026-12-17 (kanban t_b2bc4af2): staff may read each other's
    # team-room discussions. The hosted-room member session is the record, and the
    # gate reads its source — the marker room admission already enforces.
    root, eva = two_profiles
    room_msg = _seed_room(root, "s_room", "room discussion marker")
    for kwargs in ({"session_id": "s_room", "profile": "default"},
                   {"session_id": "default/s_room"}):
        result = _as(eva, **kwargs)
        assert result["success"] is True, (kwargs, result)
        assert "room discussion marker" in json.dumps(result)
    scrolled = _as(eva, session_id="s_room", profile="default", around_message_id=room_msg)
    assert scrolled["success"] is True and "room discussion marker" in json.dumps(scrolled)
    searched = _as(eva, session_id="s_room", profile="default", query="room discussion")
    assert searched["success"] is True and "room discussion marker" in json.dumps(searched)


def test_private_read_stays_blocked_beside_room_record(two_profiles):
    # The room allowance must not leak into private chats: same store, private session.
    root, eva = two_profiles
    _seed_room(root, "s_room", "room discussion marker")
    for kwargs in ({"session_id": "s_owner", "profile": "default"},
                   {"session_id": "default/s_owner"},
                   {"session_id": "s_owner", "profile": "default", "query": "secret"}):
        result = _as(eva, **kwargs)
        assert result["success"] is False, kwargs
        assert "owner secret marker" not in json.dumps(result) and "default profile" in result["error"]
    scrolled = _as(eva, session_id="s_owner", profile="default", around_message_id=1)
    assert scrolled["success"] is False and "owner secret marker" not in json.dumps(scrolled)


def test_private_chat_cannot_forge_the_room_marker_by_title(two_profiles):
    # A private chat titled like a room row is still private: the gate reads source.
    root, eva = two_profiles
    with open_persistence(profile_scope(home=root)) as db:
        seed_session(db, "s_forged", "telegram", title="Group: s_room", hidden=True)
        seed_messages(db, "s_forged", {"role": "user", "content": "forged room marker"})
    result = _as(eva, session_id="s_forged", profile="default")
    assert result["success"] is False
    assert "forged room marker" not in json.dumps(result) and "default profile" in result["error"]


def test_room_gate_covers_compression_continuations(two_profiles):
    # A compression continuation of a room record inherits the room's source, so it
    # stays readable: the gate is the source, not the row's own history.
    root, eva = two_profiles
    _seed_room(root, "s_room", "room discussion marker")
    with open_persistence(profile_scope(home=root)) as db:
        seed_session(db, "s_room_child", "bot_room", parent_session_id="s_room")
    result = _as(eva, session_id="s_room_child", profile="default")
    assert result["success"] is True, result


def test_room_reads_do_not_open_browse_or_discovery(two_profiles):
    # The allowance is per named discussion record: enumerating another profile's
    # sessions — private or room — stays confined even with a room record present.
    root, eva = two_profiles
    _seed_room(root, "s_room", "room discussion marker")
    for kwargs in ({"profile": "default"}, {"query": "marker", "profile": "default"}):
        result = _as(eva, **kwargs)
        assert result["success"] is False, kwargs
        assert "default profile" in result["error"]


def test_secondary_profile_reads_its_own_room_session(two_profiles):
    # The room allowance is for CROSS-profile reads; own-profile reads are untouched.
    _root, eva = two_profiles
    _seed_room(eva, "s_eva_room", "eva room marker")
    result = _as(eva, session_id="s_eva_room")
    assert result["success"] is True and "eva room marker" in json.dumps(result)
