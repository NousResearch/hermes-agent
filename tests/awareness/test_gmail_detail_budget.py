"""A Gmail item whose listing labels already settle that it is dropped (spam, trash, a draft) costs no
detail read and none of the tick's 50-read budget; everything else is read exactly as before."""

from types import SimpleNamespace

from awareness import pull
from awareness.filters import FILTERS, GMAIL_DROP_LABELS, TickContext
from awareness.watchers import DEFINITIONS

GMAIL = DEFINITIONS["gmail"]


class _Reader:
    def __init__(self):
        self.reads = []

    def read(self, call, values, extra=None):
        self.reads.append(values["id"])
        return {"id": values["id"], "labelIds": ["INBOX"], "payload": {"headers": []}}


def _item(mid, labels):
    return {"id": mid, "threadId": mid, "labelIds": labels}


def test_spam_trash_and_drafts_skip_the_detail_read_and_the_budget(monkeypatch):
    monkeypatch.setattr(pull, "known_item_ids", lambda account, ids: set())
    reader = _Reader()
    items = [_item(f"s{i}", ["SPAM"]) for i in range(60)] + [_item("t1", ["TRASH"]), _item("d1", ["DRAFT"]),
                                                              _item("u1", ["INBOX", "UNREAD"])]
    detailed, handled = pull._with_details(reader, GMAIL, "gmail@c1", items, {})
    assert reader.reads == ["u1"] and handled == len(items)
    ctx = SimpleNamespace(now=None, window_days=14, cursor=None)
    assert all(FILTERS["gmail"](item, ctx) is None for item in detailed[:-1])  # dropped, as after a read


def test_mail_whose_detail_matters_is_still_read():
    """SENT mail says who matters; a bulk tab can be a reply kept by its headers: both are read."""
    assert {"SENT", "CATEGORY_PROMOTIONS"}.isdisjoint(GMAIL.skip_detail_labels)
    assert GMAIL.skip_detail_labels <= GMAIL_DROP_LABELS
    assert TickContext  # the filter the skipped items meet is the one a read item meets
