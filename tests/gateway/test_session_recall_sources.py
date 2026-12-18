"""``message.recall_source.open`` reads the ref from the caller's stored reply, never from the client."""
import json
from types import SimpleNamespace

import pytest

from gateway.session_recall_sources import _parse, _receipt_item, _reopen
from persistence.core.errors import AuthorityRefusal


class _Row:
    def __init__(self, role, metadata):
        self._wire = {"role": role, "display_metadata": metadata}

    def as_wire_row(self):
        return dict(self._wire)


class _Store:
    def __init__(self, rows):
        self.messages = SimpleNamespace(read_display_message=lambda sid, mid: rows.get((sid, mid)))


RECEIPT = {"recall_sources": {"items": [
    {"provider": "notes", "source": "Trip notes", "recorded_at": "2026-11-02", "ref": "n1"},
    {"provider": "notes", "source": "Diet", "recorded_at": None, "ref": "n2"},
], "opaque": [{"provider": "legacy", "count": 2}]}}


def test_open_reads_the_stored_receipt_of_this_sessions_reply_only():
    store = _Store({("s1", 7): _Row("assistant", json.dumps(RECEIPT)), ("s1", 6): _Row("user", RECEIPT)})
    assert _receipt_item(store, "s1", 7, 1)["ref"] == "n2"
    assert _receipt_item(store, "s1", 7, 2) is None      # past the receipt
    assert _receipt_item(store, "s1", 6, 0) is None      # a user row carries no receipt
    assert _receipt_item(store, "s2", 7, 0) is None      # another session's row is not readable here
    # The client names a row and a position; a ref or provider it sends is refused outright.
    with pytest.raises(AuthorityRefusal):
        _parse({"session_id": "s1", "row_id": 7, "index": 0, "ref": "n9"})
    assert _parse({"session_id": "s1", "row_id": 7, "index": 0}) == (7, 0)


def test_open_asks_the_sessions_own_manager_and_reports_none_when_not_loaded():
    calls = []
    manager = SimpleNamespace(open_recall_source=lambda provider, ref: calls.append((provider, ref)) or "opened")
    item = RECEIPT["recall_sources"]["items"][0]
    assert _reopen(SimpleNamespace(_memory_manager=manager), item) == "opened"
    assert calls == [("notes", "n1")]
    assert _reopen(None, item) is None
    assert _reopen(SimpleNamespace(_memory_manager=None), item) is None
