"""``group_sessions.recall_scope: sender``: in a shared group chat, one member's recall never reaches another's sessions."""

import json

import pytest

from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search

GROUP = {"chat_id": "-100777", "chat_type": "group"}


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
    ("", {"alice_group", "bob_group", "anon_group", "alice_dm", "bob_dm"}),  # default `shared`: today's behaviour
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
