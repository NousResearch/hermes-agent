"""``SessionEvents.publish`` deep-copies its payload, so every str subclass whose ``__new__`` takes
more than the text must copy and pickle back as itself, fields included."""
import copy
import pickle
import sqlite3

import pytest

from agent.compaction.prepared_compaction import _Miss
from gateway.runtime_footer import FooteredReply
from gateway.session_events import SessionEvents
from hermes_cli.active_sessions import ActiveSessionRefusal
from hermes_cli.cli_backtrack import BacktrackResend
from hermes_cli.plugins_cmd_install import _ConsentRefusal
from persistence.sqlite._state.repair import _ProbeFailure
from agent.completion_notices.rendering import TimelineNotification

_db_error = sqlite3.OperationalError("disk I/O error")
_db_error.sqlite_errorcode = 778
REPLIES = [
    FooteredReply("Here it is", "gpt-5.4 · 68% · ~/projects/hermes"),
    TimelineNotification("job done", "Job finished", "background_result", "diagnostic"),
    _ConsentRefusal("dependency install declined", "deps_declined"),
    _Miss("head_moved", "head moved (3 -> 5)"),
    _ProbeFailure("fts5 read probe failed", _db_error),
    BacktrackResend("edited prompt", ordinal=2, expected="old prompt", session_id="s1", number=4),
    ActiveSessionRefusal("session is busy", "busy"),
]


def _fields(value):
    names = getattr(type(value), "__slots__", ()) or vars(value)
    return {name: getattr(value, name) for name in names}


@pytest.mark.parametrize("reply", REPLIES, ids=lambda r: type(r).__name__)
def test_reply_publishes_and_round_trips_as_itself(reply):
    events, received = SessionEvents(), []
    events.observers.add(received.append)
    events.publish("s1", {"text": reply, "messages": [{"content": reply}]})
    [frame] = received
    published = frame["params"]["payload"]["text"]
    for clone in (published, copy.deepcopy(reply), pickle.loads(pickle.dumps(reply))):  # noqa: S301 -- round-trips the test's own object: picklability is what is asserted
        assert type(clone) is type(reply)
        assert str(clone) == str(reply)
        assert _fields(clone) == _fields(reply)


def test_footered_reply_copies_keep_text_and_attributes_after_footer_changes():
    reply = FooteredReply("Here it is", "gpt-5.4 · 68%")
    reply.extra = {"turn": 2}
    reply.runtime_footer = "changed"
    for clone in (copy.deepcopy(reply), pickle.loads(pickle.dumps(reply))):  # noqa: S301 -- round-trips the test's own object: picklability is what is asserted
        assert str(clone) == "Here it is\n\ngpt-5.4 · 68%"
        assert clone.extra == {"turn": 2}
        assert clone.runtime_footer == "changed"
    assert copy.deepcopy(reply).extra is not reply.extra
