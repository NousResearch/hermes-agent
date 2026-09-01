"""Focused contracts for provenance-safe automatic title refreshes."""

import pytest

from persistence.sqlite._schema import TITLE_SOURCE_DERIVED, TITLE_SOURCE_LLM, TITLE_SOURCE_USER
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.core import CANONICAL_BOT_CHAT_TITLE
from persistence.sqlite.conversation._store.sessions import (
    create_session,
    get_session,
    set_session_hidden,
)
from persistence.sqlite.conversation._store.titles import (
    refresh_auto_title,
    set_auto_title,
    set_session_title,
)


@pytest.fixture
def db(tmp_path):
    return StoreHolder(db_path=tmp_path / "state.db")


def _auto_title(db, session_id, title, source=TITLE_SOURCE_LLM):
    create_session(db, session_id=session_id, source="cli")
    assert set_auto_title(db, session_id, title, source=source)


def _title_state(db, session_id):
    row = get_session(db, session_id)
    return row["title"], row["title_source"]


def _link_compression(db, parent_id, child_id):
    db._conn.execute(
        "UPDATE sessions SET ended_at = 10, end_reason = 'compression' WHERE id = ?",
        (parent_id,),
    )
    db._conn.execute(
        "UPDATE sessions SET parent_session_id = ?, started_at = 11 WHERE id = ?",
        (parent_id, child_id),
    )
    db._conn.commit()


def test_refresh_allows_equal_source_and_upgrade_but_refuses_downgrade(db):
    _auto_title(db, "session", "Initial Derived", TITLE_SOURCE_DERIVED)

    assert refresh_auto_title(
        db, "session", "  Refreshed\nDerived\tTitle  ", source=TITLE_SOURCE_DERIVED
    )
    assert _title_state(db, "session") == ("Refreshed Derived Title", "derived")

    assert refresh_auto_title(db, "session", "Upgraded LLM Title", source=TITLE_SOURCE_LLM)
    assert _title_state(db, "session") == ("Upgraded LLM Title", "llm")

    assert not refresh_auto_title(
        db, "session", "Must Not Downgrade", source=TITLE_SOURCE_DERIVED
    )
    assert _title_state(db, "session") == ("Upgraded LLM Title", "llm")


def test_refresh_never_overwrites_user_or_legacy_provenance(db):
    _auto_title(db, "user", "Automatic Before Rename")
    assert set_session_title(db, "user", "User Rename")

    _auto_title(db, "legacy", "Legacy Title")
    db._conn.execute("UPDATE sessions SET title_source = NULL WHERE id = 'legacy'")
    db._conn.commit()

    for session_id, expected in (
        ("user", ("User Rename", "user")),
        ("legacy", ("Legacy Title", None)),
    ):
        assert not refresh_auto_title(db, session_id, "Late Automatic Title", source="llm")
        assert _title_state(db, session_id) == expected


def test_refresh_preserves_hidden_canonical_bot_chat_identity(db):
    _auto_title(
        db,
        "canonical",
        CANONICAL_BOT_CHAT_TITLE,
        TITLE_SOURCE_DERIVED,
    )
    assert set_session_hidden(db, "canonical", True)

    assert not refresh_auto_title(db, "canonical", "New Topic", source=TITLE_SOURCE_LLM)
    assert _title_state(db, "canonical") == (
        CANONICAL_BOT_CHAT_TITLE,
        TITLE_SOURCE_DERIVED,
    )

    assert set_session_hidden(db, "canonical", False)
    assert refresh_auto_title(db, "canonical", "New Topic", source=TITLE_SOURCE_LLM)
    assert _title_state(db, "canonical") == ("New Topic", TITLE_SOURCE_LLM)


def test_refresh_does_not_steal_title_from_hidden_canonical_ancestor(db):
    _auto_title(
        db,
        "parent",
        CANONICAL_BOT_CHAT_TITLE,
        TITLE_SOURCE_DERIVED,
    )
    assert set_session_hidden(db, "parent", True)
    _auto_title(db, "child", "Child Provisional Title", TITLE_SOURCE_DERIVED)
    _link_compression(db, "parent", "child")

    assert not refresh_auto_title(
        db,
        "child",
        CANONICAL_BOT_CHAT_TITLE,
        source=TITLE_SOURCE_LLM,
    )
    assert _title_state(db, "parent") == (
        CANONICAL_BOT_CHAT_TITLE,
        TITLE_SOURCE_DERIVED,
    )
    assert _title_state(db, "child") == ("Child Provisional Title", "derived")


def test_empty_refresh_preserves_existing_automatic_title_and_source(db):
    _auto_title(db, "session", "Existing Derived", TITLE_SOURCE_DERIVED)

    for empty_title in (None, "", " \n\t "):
        assert not refresh_auto_title(db, "session", empty_title, source=TITLE_SOURCE_LLM)
        assert _title_state(db, "session") == ("Existing Derived", "derived")


def test_refresh_rejects_non_automatic_sources_and_missing_sessions(db):
    _auto_title(db, "known", "Known Title")

    with pytest.raises(ValueError, match="invalid automatic title source"):
        refresh_auto_title(db, "known", "Nope", source="user")
    assert not refresh_auto_title(db, "missing", "No Session", source="llm")


def test_refresh_rejects_non_lineage_collisions_without_losing_current_title(db):
    _auto_title(db, "target", "Current Title")
    _auto_title(db, "other", "Taken Title")

    with pytest.raises(ValueError, match="already in use by session other"):
        refresh_auto_title(db, "target", "Taken Title", source="llm")
    assert _title_state(db, "target") == ("Current Title", "llm")
    assert _title_state(db, "other") == ("Taken Title", "llm")


@pytest.mark.parametrize(
    ("ancestor_source", "refresh_source"),
    ((TITLE_SOURCE_USER, TITLE_SOURCE_LLM),
     (TITLE_SOURCE_LLM, TITLE_SOURCE_DERIVED)),
)
def test_refresh_protects_manual_or_higher_authority_compression_ancestor(
    db, ancestor_source, refresh_source
):
    _auto_title(db, "parent", "Conversation Title", TITLE_SOURCE_DERIVED)
    if ancestor_source == TITLE_SOURCE_USER:
        assert set_session_title(db, "parent", "Conversation Title")
    else:
        assert refresh_auto_title(db, "parent", "Conversation Title", source=ancestor_source)
    _auto_title(db, "child", "Child Provisional Title", TITLE_SOURCE_DERIVED)
    _link_compression(db, "parent", "child")

    assert not refresh_auto_title(db, "child", "Conversation Title", source=refresh_source)
    assert _title_state(db, "parent") == ("Conversation Title", ancestor_source)
    assert _title_state(db, "child") == ("Child Provisional Title", "derived")


def test_refresh_transfers_allowed_automatic_ancestor_and_clears_provenance(db):
    _auto_title(db, "parent", "Conversation Title", TITLE_SOURCE_DERIVED)
    _auto_title(db, "child", "Child Provisional Title", TITLE_SOURCE_DERIVED)
    _link_compression(db, "parent", "child")

    assert refresh_auto_title(db, "child", "Conversation Title", source=TITLE_SOURCE_LLM)
    assert _title_state(db, "parent") == (None, None)
    assert _title_state(db, "child") == ("Conversation Title", "llm")


def test_refresh_cas_does_not_clobber_a_user_rename(db):
    """A late LLM result must lose once a user rename has changed provenance."""
    _auto_title(db, "session", "Initial Automatic Title")
    assert set_session_title(db, "session", "Concurrent User Rename")

    assert not refresh_auto_title(db, "session", "Late LLM Result", source="llm")
    assert _title_state(db, "session") == ("Concurrent User Rename", "user")
