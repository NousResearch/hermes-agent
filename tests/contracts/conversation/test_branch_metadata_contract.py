"""Decision 4 branch metadata on both backends: ``set_session_label`` / ``set_branch_summary`` round trip through
the session-record read verb, survive a reopen, default to NULL, clear with an empty string, answer False for an
unknown session with nothing written, pass at exactly the cap and refuse one character more (``MetadataTooLong``,
nothing written); the row projection (``as_session_row()``) carries neither column in this mission."""

import pytest

from persistence import SessionId
from persistence.conversation.sessions import (
    BRANCH_SUMMARY_MAX_CHARS, LABEL_MAX_CHARS, SESSION_ROW_COLUMNS, MetadataTooLong, NewSession,
)

SID, OTHER = SessionId("meta"), SessionId("meta-other")


def _create(store, sid=SID):
    store.sessions.create(NewSession(session_id=sid, source="cli", model="m", system_prompt="p"))


def test_row_projection_is_unchanged(backend, scope_a):
    """The ruling of d0014: the record read verb serves both fields; the row, listing, export and gateway exposure
    is one follow-up, so the row projection carries neither column in this mission."""
    assert not {"label", "branch_summary"} & set(SESSION_ROW_COLUMNS)
    store = backend.open(scope_a)
    _create(store)
    assert store.sessions.set_session_label(SID, "alpha") is True
    assert store.sessions.set_branch_summary(SID, "the config audit") is True
    assert not {"label", "branch_summary"} & set(store.sessions.get(SID).as_session_row())


def test_round_trip_reopen_default_and_clear(backend, scope_a):
    store = backend.open(scope_a)
    _create(store)
    record = store.sessions.get(SID)
    assert record.label is None and record.branch_summary is None                    # NULL default
    assert store.sessions.set_session_label(SID, "alpha") is True
    assert store.sessions.set_branch_summary(SID, "the config audit") is True
    record = store.sessions.get(SID)
    assert (record.label, record.branch_summary) == ("alpha", "the config audit")   # the record read verb
    again = backend.open(scope_a)                                                   # CONTRACT: durable across a reopen
    reopened = again.sessions.get(SID)
    assert (reopened.label, reopened.branch_summary) == ("alpha", "the config audit")
    assert again.sessions.set_session_label(SID, "") is True                        # clear with an empty string
    assert again.sessions.get(SID).label is None
    assert again.sessions.set_branch_summary(SID, "") is True
    assert again.sessions.get(SID).branch_summary is None


def test_unknown_session_is_false_and_writes_nothing(backend, scope_a):
    store = backend.open(scope_a)
    assert store.sessions.set_session_label(OTHER, "x") is False
    assert store.sessions.set_branch_summary(OTHER, "x") is False
    _create(store, OTHER)
    record = store.sessions.get(OTHER)
    assert record.label is None and record.branch_summary is None                   # nothing written


def test_length_rule_passes_at_the_cap_and_refuses_one_more(backend, scope_a):
    store = backend.open(scope_a)
    _create(store)
    assert store.sessions.set_session_label(SID, "x" * LABEL_MAX_CHARS) is True      # exactly the cap passes
    assert store.sessions.set_branch_summary(SID, "y" * BRANCH_SUMMARY_MAX_CHARS) is True
    for write, text in ((store.sessions.set_session_label, "x" * (LABEL_MAX_CHARS + 1)),
                        (store.sessions.set_branch_summary, "y" * (BRANCH_SUMMARY_MAX_CHARS + 1))):
        with pytest.raises(MetadataTooLong):
            write(SID, text)                                                        # one more refuses
    record = store.sessions.get(SID)
    assert record.label == "x" * LABEL_MAX_CHARS and record.branch_summary == "y" * BRANCH_SUMMARY_MAX_CHARS   # nothing written by a refusal
