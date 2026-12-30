"""The SQLite listing preview trims leading whitespace before the head cut, so every cut preview carries the ``...``
marker and the shaped text is the first 60 characters of the message's text."""

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, RecentBrowseQuery
from session_rules.turns import _SINGLE_SKILL_INSTRUCTION, _SINGLE_SKILL_MARKER, _SKILL_INVOCATION_PREFIX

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


def test_previews_carry_no_terminal_escapes_and_keep_the_prompt_count(backend, scope_a):
    """A sender's first message can hold OSC/CSI bytes and every listing prints the preview; the skill parse still
    comes first, because it reads a control character too."""
    store = backend.open(scope_a)
    escapes = "\x1b]0;PWNED\x07\x1b]52;c;ZWNobw==\x07\x1b[2J\x9b31m"
    typed = (f"hi {escapes}there\r\x07done", escapes, f"{escapes}last one")
    store.sessions.create(NewSession("s_esc", "telegram"))
    for text in typed:
        store.messages.append("s_esc", NewMessage(role="user", content=text))
    # A listing reads the first and last 400 characters of a skill turn, joined by a control character.
    header, asked = f'{_SKILL_INVOCATION_PREFIX}"work" skill{_SINGLE_SKILL_MARKER}', "fix the title leak "
    body = "x" * (400 - len(header) - len(_SINGLE_SKILL_INSTRUCTION) - len(asked) - 2)
    store.sessions.create(NewSession("s_skill", "cli"))
    store.messages.append("s_skill", NewMessage(role="user", content=(
        f"{header} {body} {_SINGLE_SKILL_INSTRUCTION}{asked}" + "and " * 200 + "UNRELATED " * 40)))

    previews = {entry.session_id: entry.preview for entry in store.sessions.list_recent_sessions(RecentBrowseQuery(limit=10))}
    assert previews["s_esc"] == "hi there done"
    assert previews["s_skill"] == "/work — fix the title leak"
    timeline = store.messages.read_session_timeline("s_esc")
    assert [entry.preview for entry in timeline.entries] == ["hi there done", "\u2026", "last one"] and timeline.total == 3
