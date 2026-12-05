"""Outbound Matrix relations may only target room event IDs.

The gateway passes the adapter whatever anchor it holds for the message being
replied to. When a conversation starts on Matrix and continues in the desktop
app, that anchor is a session-store message ID (a bare 32-hex digest) with no
Matrix event behind it. Writing it into ``m.relates_to.m.in_reply_to.event_id``
names an event no client can resolve: Sable rendered 23 such events as
"Could not read event: m.room.encrypted" and Haven hid them entirely, across
six days (Nov 30 - Dec 5 2026), while every event with a ``$`` target or no
target read normally.
"""

from plugins.platforms.matrix.adapter import MatrixAdapter

THREAD_ROOT = "$GmnUjPjpaNCEX4VEflB1ghC8i2wCnsppinvl2FjIjYw"
OTHER_EVENT = "$abcdefghijklmnopqrstuvwxyz0123456789"
SESSION_MESSAGE_ID = "79863e7537414cd8993d901805fc710e"


def _render(reply_to=None, thread_id=None):
    content = {"msgtype": "m.text", "body": "hello"}
    MatrixAdapter._apply_relation_metadata(
        object.__new__(MatrixAdapter),
        content,
        reply_to=reply_to,
        metadata={"thread_id": thread_id} if thread_id else None,
    )
    return content


def _relation_targets(content):
    """Every event ID the payload points at, wherever it appears."""
    rel = content.get("m.relates_to") or {}
    targets = [rel["event_id"]] if rel.get("event_id") else []
    in_reply_to = (rel.get("m.in_reply_to") or {}).get("event_id")
    if in_reply_to:
        targets.append(in_reply_to)
    return targets


def test_matrix_reply_target_is_preserved():
    content = _render(reply_to=OTHER_EVENT)
    assert content["m.relates_to"] == {"m.in_reply_to": {"event_id": OTHER_EVENT}}


def test_thread_root_is_preserved():
    rel = _render(thread_id=THREAD_ROOT)["m.relates_to"]
    assert rel["rel_type"] == "m.thread"
    assert rel["event_id"] == THREAD_ROOT
    assert rel["is_falling_back"] is True
    assert rel["m.in_reply_to"] == {"event_id": THREAD_ROOT}


def test_reply_inside_thread_keeps_both_targets():
    rel = _render(reply_to=OTHER_EVENT, thread_id=THREAD_ROOT)["m.relates_to"]
    assert rel["event_id"] == THREAD_ROOT
    assert rel["m.in_reply_to"] == {"event_id": OTHER_EVENT}


def test_session_store_id_is_never_written_as_reply_target():
    assert "m.relates_to" not in _render(reply_to=SESSION_MESSAGE_ID)


def test_session_store_id_falls_back_to_thread_root():
    rel = _render(reply_to=SESSION_MESSAGE_ID, thread_id=THREAD_ROOT)["m.relates_to"]
    assert rel["event_id"] == THREAD_ROOT
    assert rel["m.in_reply_to"] == {"event_id": THREAD_ROOT}


def test_session_store_id_is_never_written_as_thread_root():
    content = _render(reply_to=OTHER_EVENT, thread_id=SESSION_MESSAGE_ID)
    assert content["m.relates_to"] == {"m.in_reply_to": {"event_id": OTHER_EVENT}}


def test_plain_message_gets_no_relation():
    assert _render() == {"msgtype": "m.text", "body": "hello"}


def test_empty_targets_are_ignored():
    assert "m.relates_to" not in _render(reply_to="", thread_id="")


def test_every_emitted_relation_target_is_a_room_event_id():
    cases = [
        {},
        {"reply_to": OTHER_EVENT},
        {"thread_id": THREAD_ROOT},
        {"reply_to": OTHER_EVENT, "thread_id": THREAD_ROOT},
        {"reply_to": SESSION_MESSAGE_ID},
        {"reply_to": SESSION_MESSAGE_ID, "thread_id": THREAD_ROOT},
        {"reply_to": OTHER_EVENT, "thread_id": SESSION_MESSAGE_ID},
    ]
    for case in cases:
        targets = _relation_targets(_render(**case))
        assert all(t.startswith("$") for t in targets), (case, targets)
