"""Titling at turn start reads a few messages of the chat, however long the chat is.

It used to parse every past user message on every turn, only to count them, so the wait before a request
went out grew with the chat and with how much its messages say.
"""
import pytest

from agent import title_generator


def _turns(count):
    return [row for i in range(count) for row in (
        {"role": "user", "content": f"step {i}"}, {"role": "assistant", "content": f"done {i}"})]


def test_a_long_chat_costs_titling_no_more_reads_than_a_short_one(monkeypatch):
    read = []
    original = title_generator.is_titleable_user_message
    monkeypatch.setattr(title_generator, "is_titleable_user_message", lambda *a: read.append(a) or original(*a))
    monkeypatch.setattr(title_generator, "_has_upgraded_title", lambda *a, **k: True)

    def reads(turns):
        read.clear()
        assert title_generator.maybe_auto_title(object(), "s", "and now this", _turns(turns)) is None
        return len(read)
    assert reads(200) == reads(10)


@pytest.mark.parametrize("asked, titled", [(1, True), (2, True), (3, True), (4, False), (9, False)])
def test_a_placeholder_title_still_gets_the_first_three_turns(monkeypatch, asked, titled):
    monkeypatch.setattr(title_generator, "_has_upgraded_title", lambda *a, **k: False)
    monkeypatch.setattr(title_generator, "_session_is_untitled", lambda *a, **k: False)
    monkeypatch.setattr(title_generator, "_auto_title_enabled", lambda: True)
    monkeypatch.setattr(title_generator, "_model_title_upgrade_enabled", lambda: False)
    named = []
    monkeypatch.setattr(title_generator, "apply_instant_title", lambda *a, **k: named.append(a))
    machinery = [{"role": "user", "content": "   "}] * 5  # stored under role=user, asked by nobody
    title_generator.maybe_auto_title(object(), "s", "fix the scheduler", machinery + _turns(asked))
    assert bool(named) is titled
