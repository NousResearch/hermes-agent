"""``group_sessions.recall_scope: sender``: in a shared group chat, one member's recall never reaches another's sessions."""

import json
import os

import pytest

from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools import session_search_tool
from tools.session_search_tool import session_search

GROUP = {"chat_id": "-100777", "chat_type": "group"}
ALL = {"alice_group", "bob_group", "anon_group", "alice_dm", "bob_dm"}


@pytest.fixture(autouse=True)
def _no_ambient_turn(monkeypatch):
    """No gateway turn bound unless a test binds one (a shell running inside a turn exports its vars)."""
    for name in [n for n in os.environ if n.startswith("HERMES_SESSION_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def db(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
        # Alice and Bob each have a per-user session in one Telegram group, plus DMs; one group row has no sender.
        for sid, user, chat in (("alice_group", "111", GROUP), ("bob_group", "222", GROUP),
                                ("anon_group", None, GROUP),
                                ("alice_dm", "111", {"chat_id": "111", "chat_type": "dm"}),
                                ("bob_dm", "222", {"chat_id": "222", "chat_type": "dm"})):
            seed_session(handle, sid, "telegram", user_id=user, **chat)
            seed_messages(handle, sid, {"role": "user", "content": f"{sid} private budget figure"},
                          {"role": "assistant", "content": f"noted the budget for {sid}"})
        seed_session(handle, "bob_now", "telegram", user_id="222", **GROUP)  # Bob's live turn
        yield handle


def _set_config(text: str) -> None:
    (get_hermes_home() / "config.yaml").write_text(text, encoding="utf-8")


def _found(raw: str) -> set[str]:
    payload = json.loads(raw)
    return {r["session_id"] for r in payload.get("results", [])}


@pytest.mark.parametrize("config, expected", [
    ("", ALL),  # default `shared`: today's behaviour
    ("group_sessions:\n  recall_scope: sender\n", {"bob_group"}),
])
def test_group_member_recall_is_limited_to_their_own_sessions(db, config, expected):
    _set_config(config)
    search = _found(session_search(query="budget", limit=10, db=db, current_session_id="bob_now", persistence=db))
    browse = _found(session_search(limit=10, db=db, current_session_id="bob_now", persistence=db)) - {"bob_now"}
    read_alice = json.loads(session_search(session_id="alice_group", db=db, current_session_id="bob_now",
                                           persistence=db))
    assert search == expected
    assert browse == expected
    assert (read_alice.get("success") is not False) == ("alice_group" in expected)


def test_operator_listed_sender_also_recalls_their_own_dms_only(db):
    _set_config("group_sessions:\n  recall_scope: sender\n  recall_operators: ['telegram:222']\n")
    found = _found(session_search(query="budget", limit=10, db=db, current_session_id="bob_now", persistence=db))
    assert found == {"bob_group", "bob_dm"}


SENDER = "group_sessions:\n  recall_scope: sender\n"
LIVE_GROUP = {"HERMES_SESSION_PLATFORM": "telegram", "HERMES_SESSION_CHAT_ID": "-100777", "HERMES_SESSION_CHAT_TYPE": "group"}


def _bind_live_turn(monkeypatch, actor: str) -> None:
    """The gateway context of a turn in the shared group, asked by *actor* (``""``: several senders joined it)."""
    for name, value in {**LIVE_GROUP, "HERMES_SESSION_ACTOR_ID": actor}.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("actor, expected", [("222", {"bob_group"}), ("", set())])
def test_shared_thread_scopes_to_the_live_actor_not_the_session_owner(db, monkeypatch, actor, expected):
    # One shared thread session, stored under Alice (its first sender, an operator); Bob asks now.
    seed_session(db, "thread_now", "telegram", user_id="111", **GROUP)
    _set_config(SENDER + "  recall_operators: ['telegram:111']\n")
    _bind_live_turn(monkeypatch, actor)
    assert _found(session_search(query="budget", limit=10, db=db, current_session_id="thread_now",
                                 persistence=db)) == expected


def test_caller_row_without_chat_type_keeps_the_live_group_scope(db, monkeypatch):
    # A delegated subagent's (or legacy) session row carries no chat origin of its own.
    seed_session(db, "subagent_now", "telegram")
    _set_config(SENDER)
    _bind_live_turn(monkeypatch, "222")
    assert _found(session_search(query="budget", limit=10, db=db, current_session_id="subagent_now",
                                 persistence=db)) == {"bob_group"}


@pytest.mark.parametrize("config, opens_profile", [("", True), (SENDER, False)])
def test_group_caller_cannot_select_another_profile(db, monkeypatch, config, opens_profile):
    # No gateway context at all: the caller's own stored group row alone must keep it scoped.
    opened = []
    monkeypatch.setattr(session_search_tool, "_resolve_profile_db", lambda profile, handles: opened.append(profile) or db)
    _set_config(config)
    payload = json.loads(session_search(query="budget", limit=10, db=db, current_session_id="bob_now",
                                        profile="other", persistence=db))
    assert bool(opened) == opens_profile
    assert (payload.get("success") is False) == (not opens_profile)


@pytest.mark.parametrize("current, expected", [
    ("bob_now", {"bob_group"}),  # a group caller stays scoped to its own sessions
    (None, {"alice_group", "bob_group", "anon_group", "alice_dm", "bob_dm"}),  # CLI keeps today's recall
])
def test_unparseable_config_does_not_reopen_shared_group_recall(db, current, expected):
    _set_config(SENDER + "  recall_operators: [unterminated\n")
    assert _found(session_search(query="budget", limit=10, db=db, current_session_id=current,
                                 persistence=db)) == expected


def _caller_row_unreadable(monkeypatch, db, caller: str) -> None:
    """``sessions.get`` raises for *caller*'s own row only (a transient store error)."""
    real_get = db.sessions.get

    def get(session_id, *args, **kwargs):
        if session_id == caller:
            raise RuntimeError("database is locked")
        return real_get(session_id, *args, **kwargs)
    monkeypatch.setattr(db.sessions, "get", get)


@pytest.mark.parametrize("config, live, expected", [
    (SENDER, None, set()),  # no live chat: an unknown origin admits nothing
    ("", None, ALL),  # default `shared` never reads the caller's row
    (SENDER, {**LIVE_GROUP, "HERMES_SESSION_ACTOR_ID": "222"}, {"bob_group"}),  # the live chat still scopes
    (SENDER, {"HERMES_SESSION_PLATFORM": "telegram", "HERMES_SESSION_CHAT_ID": "222",
              "HERMES_SESSION_CHAT_TYPE": "dm", "HERMES_SESSION_ACTOR_ID": "222"}, ALL),  # a live DM is unlimited
], ids=["sender-no-live", "shared-default", "sender-live-group", "sender-live-dm"])
def test_unreadable_caller_row_does_not_broaden_scoped_recall(db, monkeypatch, config, live, expected):
    _set_config(config)
    for name, value in (live or {}).items():
        monkeypatch.setenv(name, value)
    _caller_row_unreadable(monkeypatch, db, "bob_now")
    payload = json.loads(session_search(query="budget", limit=10, db=db, current_session_id="bob_now",
                                        persistence=db))
    # A real (empty) result, not an error payload that would also read as "nothing found".
    assert payload.get("success") is True
    assert {r["session_id"] for r in payload["results"]} == expected


def test_missing_caller_row_keeps_unscoped_recall(db):
    """A caller id with no stored row (CLI, cron) is absent, not unreadable: sender scope leaves it unlimited."""
    _set_config(SENDER)
    assert db.sessions.get("no_such_session") is None
    payload = json.loads(session_search(query="budget", limit=10, db=db, current_session_id="no_such_session",
                                        persistence=db))
    assert payload.get("success") is True
    assert {r["session_id"] for r in payload["results"]} == ALL


@pytest.mark.parametrize("config, opens_profile", [("", True), (SENDER, False)])
def test_unreadable_caller_row_cannot_select_another_profile(db, monkeypatch, config, opens_profile):
    opened = []
    monkeypatch.setattr(session_search_tool, "_resolve_profile_db", lambda profile, handles: opened.append(profile) or db)
    _set_config(config)
    _caller_row_unreadable(monkeypatch, db, "bob_now")
    payload = json.loads(session_search(query="budget", limit=10, db=db, current_session_id="bob_now",
                                        profile="other", persistence=db))
    assert bool(opened) == opens_profile
    assert (payload.get("success") is False) == (not opens_profile)


def test_browse_hides_an_out_of_scope_compression_root_title(db):
    # Bob's live tip continues a compressed root nobody is stored as the sender of.
    seed_session(db, "anon_root", "telegram", title="alice launch codename", end_reason="compression", **GROUP)
    seed_session(db, "bob_tip", "telegram", user_id="222", parent_session_id="anon_root", **GROUP)
    seed_messages(db, "bob_tip", {"role": "user", "content": "follow up"})
    _set_config(SENDER)
    payload = json.loads(session_search(limit=10, db=db, current_session_id="bob_now", persistence=db))
    titles = {r["session_id"]: r.get("title") for r in payload["results"]}
    assert "bob_tip" in titles and titles["bob_tip"] != "alice launch codename"
