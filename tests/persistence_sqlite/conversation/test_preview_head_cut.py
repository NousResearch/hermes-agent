"""The SQLite listing preview trims leading whitespace before the head cut, so every cut preview carries the ``...``
marker and the shaped text is the first 60 characters of the message's text."""

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, RecentBrowseQuery

KEY = "AIza" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"


@pytest.mark.parametrize("lead", ["", "\n\n\t  ", " " * 20])
def test_recent_preview_cuts_after_the_leading_whitespace(backend, scope_a, lead):
    store = backend.open(scope_a)
    text = f"{'x' * 24} {KEY} is the key"
    store.sessions.create(NewSession("s_cut", "cli"))
    store.messages.append("s_cut", NewMessage(role="user", content=lead + text))
    store.sessions.create(NewSession("s_dots", "cli"))
    store.messages.append("s_dots", NewMessage(role="user", content="wait..."))

    previews = {entry.session_id: entry.preview
                for entry in store.sessions.list_recent_sessions(RecentBrowseQuery(limit=10))}

    assert previews["s_cut"] == text[:60] + "..."
    assert previews["s_dots"] == "wait..."


LONG = "/srv/shared documents/" + "quarterly planning/" * 12


@pytest.mark.parametrize(("content", "label"), [
    (f"@file:`{LONG}Q3 plan.pdf` Please review this and build the deck", "Please review this and build the deck"),
    (f"@file:`{LONG}a.pdf` @file:`{LONG}b.pdf`\n@folder:/srv/reports\n\nCompare these", "Compare these"),
    (f"@file:`{LONG}Q3 plan.pdf`", "Q3 plan.pdf"),
    # As stored once the turn has read (or refused) the files.
    ("@file:/srv/a.pdf Review this\n\n--- Context Warnings ---\n- @file:/srv/a.pdf: not allowed", "Review this"),
    ("@file:/srv/a.md\n\n--- Attached Context ---\n\nnotes", "a.md"),
    ("@file:/srv/a/報告.pdf @file:/srv/b/報告.pdf", "報告.pdf, 報告.pdf"),
    ("@folder:`C:\\Team docs\\2026\\`", "2026"),
    ("@file:/srv/attachments/web-0123456789abcdef-plan.pdf", "plan.pdf"),
    ("```\n@file:/srv/a.pdf\n```", "``` @file:/srv/a.pdf ```"),
    ("Explain @file:/srv/a.pdf", "Explain @file:/srv/a.pdf"),
])
def test_preview_of_a_chat_opened_with_files_is_the_typed_words(backend, scope_a, content, label):
    store = backend.open(scope_a)
    store.sessions.create(NewSession("s_file", "cli"))
    store.messages.append("s_file", NewMessage(role="user", content=content))

    previews = [entry.preview for entry in store.sessions.list_recent_sessions(RecentBrowseQuery(limit=10))]

    assert previews == [label]
    assert [m.content for m in store.messages.read_conversation("s_file")] == [content]
