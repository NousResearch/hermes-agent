"""Arabic written with harakat is found by a query typed without them, which is how Arabic is normally typed."""

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession

DOCS = ["هذا البند مرجّح", "الحالة مُثبت", "كتب مُحَمَّدٌ", "مرج أخضر"]


@pytest.mark.parametrize("query, expected", [("مرجح", [0]), ("مثبت", [1]), ("محمد", [2]), ("مرجّح", [0]), ("مرح", [])])
def test_harakat_do_not_hide_a_message(backend, scope_a, query, expected):
    store = backend.open(scope_a)
    store.sessions.create(NewSession("marks", "cli"))
    positions = {
        store.messages.append("marks", NewMessage("user", text, 1700000000.0 + index)): index
        for index, text in enumerate(DOCS)
    }
    hits = store.search.search_messages(query)
    assert sorted(positions[hit.message_id] for hit in hits) == expected
