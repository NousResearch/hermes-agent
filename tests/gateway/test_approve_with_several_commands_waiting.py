"""With several commands waiting in one chat, a typed approve that does not say which one approves nothing.

It used to approve the oldest, although the person had most likely just read the newest prompt.
"""

import asyncio

import pytest

from tests.gateway.test_approval_answer_slash_gate import (  # _clean_state: autouse fixture
    ADMIN, _clean_state, _event, _raise_approval, _runner)


@pytest.fixture
def chat(monkeypatch):
    """``(ask, say)``: raise a command approval in the chat, and send a typed answer returning the reply."""
    from approval import schedule_card
    monkeypatch.setattr(schedule_card, "_numbers_given", {})
    runner = _runner({})
    key = runner._session_key_for_source(_event(ADMIN, "").source)
    runner.adapters[_event(ADMIN, "").source.platform].typed_command_prefix = "!"  # the reply names what this chat can type
    monkeypatch.setattr(runner, "_deliver_approval_confirmation", lambda _e, text, _k: asyncio.sleep(0, text))

    def ask(command, **data):
        entry = _raise_approval(key, "telegram")
        entry.data.update(command=command, **data)
        return entry

    def say(typed):
        event = _event(ADMIN, typed)
        if typed.startswith("/approve"):
            return asyncio.run(runner._handle_approve_command(event))
        if typed.startswith("/deny"):
            return asyncio.run(runner._handle_deny_command(event))
        assert asyncio.run(runner._route_plaintext_approval_while_busy(event, key))
        return runner._delivery_adapter_for(event.source)._send_with_retry.await_args.kwargs["content"]
    return ask, say


@pytest.mark.parametrize("typed", ["/approve", "/approve session", "/approve always", "/approve please",
                                   "/approve command", "/approve all 2", "yes", "always"])
def test_an_approve_that_names_no_command_approves_nothing_and_lists_them(chat, typed):
    ask, say = chat
    first, second = ask("rm -rf /srv/a"), ask("rm -rf /srv/b")
    reply = say(typed)
    assert first.result is None and second.result is None
    assert "1. rm -rf /srv/a\n2. rm -rf /srv/b" in reply and "!approve 1" in reply and "!approve all" in reply, reply


def test_a_number_approves_that_command_and_all_approves_every_one(chat):
    ask, say = chat
    first, second, third = (ask(f"rm -rf /srv/{n}") for n in "abc")
    say("/approve")
    say("/approve all 2")  # one or all of them? neither
    assert (first.result, second.result, third.result) == (None, None, None)
    say("/approve 2 session")
    assert (first.result, second.result, third.result) == (None, "session", None)
    say("/approve all")
    assert (first.result, third.result) == ("once", "once")


def test_a_request_whose_asker_stopped_waiting_is_not_listed(chat):
    ask, say = chat
    first, gone, third = (ask(f"rm -rf /srv/{n}") for n in "abc")
    gone.ended = lambda: True
    reply = say("/approve")
    assert "1. rm -rf /srv/a\n2. rm -rf /srv/c" in reply and "/srv/b" not in reply, reply
    say("/approve 2")
    assert (first.result, gone.result, third.result) == (None, None, "once")


def test_a_number_never_moves_to_another_command(chat):
    """The list is on screen while the queue changes: 2 stays 2 when 1 is gone, 1 answers nothing, and a
    command that arrived later has no number until a reply showed it."""
    ask, say = chat
    first, second = ask("rm -rf /srv/a"), ask("rm -rf /srv/b")
    say("/approve")
    say("/approve 1")
    assert first.result == "once"
    assert "2. rm -rf /srv/b" in say("/approve 1") and second.result is None
    third = ask("rm -rf /srv/c")
    assert "3. rm -rf /srv/c" in say("/approve 3") and third.result is None
    say("/approve 3")
    assert third.result == "once" and second.result is None
    fourth = ask("rm -rf /srv/d")  # 3 was given out while the second still waits: never again
    assert "4. rm -rf /srv/d" in say("/approve 3") and fourth.result is None
    say("/approve 2")
    assert second.result == "once" and fourth.result is None


def test_an_answered_list_gives_its_numbers_to_no_later_command(chat):
    ask, say = chat
    ask("rm -rf /srv/a"), ask("rm -rf /srv/b")
    say("/approve")
    later = [ask("rm -rf /srv/c"), ask("rm -rf /srv/d")]
    say("/approve 1,2")
    assert "3. rm -rf /srv/c\n4. rm -rf /srv/d" in say("/approve")
    say("/approve 1")
    assert [entry.result for entry in later] == [None, None]


def test_one_waiting_command_and_deny_work_as_before(chat):
    ask, say = chat
    first, second = ask("rm -rf /srv/a"), ask("rm -rf /srv/b")
    say("/deny")
    assert (first.result, second.result) == ("deny", None)
    say("yes")
    assert second.result == "once"


def test_numbers_beside_a_job_suggestion_need_the_word_command(chat):
    """Both a listed command 1 and a job 1 wait: a bare number could mean either."""
    ask, say = chat
    first, second = ask("rm -rf /srv/a"), ask("rm -rf /srv/b")
    jobs = [{"index": i, "name": f"J{i}", "summary": "x"} for i in (1, 2)]
    suggestion = ask("<cronjob_manage>", kind="schedule", pattern_key="cron_create", jobs=jobs)
    for typed in ("yes", "/approve", "/approve all"):
        reply = say(typed)
        assert "2. rm -rf /srv/b" in reply and "!approve command 1" in reply and "/approve jobs" in reply, reply
    hint = say("/approve 1")
    assert "/approve command" in hint and "/approve jobs 1,3" in hint  # what the hint offers must not be refused again
    assert (first.result, second.result, suggestion.result) == (None, None, None)
    say("/approve command 2")
    assert (first.result, second.result, suggestion.result) == (None, "once", None)
    say("/approve jobs 1")
    assert suggestion.include == [1] and first.result is None


def test_a_number_from_an_answered_list_never_picks_a_job(chat):
    """The list's commands are answered and a job card waits now: 1 on screen is still the command, so
    the job is only taken with the word ``jobs``. A number no list gave out means the job right away."""
    ask, say = chat
    ask("rm -rf /srv/a"), ask("rm -rf /srv/b")
    say("/approve")
    say("/approve all")
    jobs = [{"index": i, "name": f"J{i}", "summary": "x"} for i in (1, 2, 3)]
    first = ask("<cronjob_manage>", kind="schedule", pattern_key="cron_create", jobs=jobs)
    for typed in ("/approve 1", "/approve 2,3"):
        reply = say(typed)
        assert first.result is None and "/approve jobs 1,3" in reply and "command approval" not in reply, reply
    say("/approve jobs 1")
    assert first.result == "once" and first.include == [1]
    second = ask("<cronjob_manage>", kind="schedule", pattern_key="cron_create", jobs=jobs)
    say("/approve 3")
    assert second.result == "once" and second.include == [3]


def _rows(reply):
    return [line.split(". ", 1)[1] for line in reply.split("```")[1].strip().splitlines()]


def test_different_requests_never_share_a_row(chat):
    """Alike at both ends, or alike in full and only the reason differs: the row shows what differs."""
    ask, say = chat
    ask("rm -rf /srv/plain", description="not needed")
    for name in ("alpha", "beta", "beta2"):
        ask(f"cd /srv/{'w' * 150} && deploy {name} && echo {'z' * 150}")
    for reason in ("mail to bob", "mail to eve"):
        ask("<send_email> (plugin approval rule)", description=reason)
    rows = _rows(say("/approve"))
    assert rows[0] == "rm -rf /srv/plain"
    for row, shown in zip(rows[1:], ("deploy alpha &&", "deploy beta &&", "deploy beta2 &&", "to bob", "to eve"), strict=True):
        assert shown in row, rows
    assert max(map(len, rows)) <= 260, rows


def test_line_breaks_and_indentation_stay_visible_in_a_row(chat):
    ask, say = chat
    for command in ("rm -rf /srv/a /srv/b", "rm -rf /srv/a\n/srv/b", "if x:\n  a()\n  b()", "if x:\n  a()\nb()"):
        ask(command)
    assert _rows(say("/approve")) == ["rm -rf /srv/a /srv/b", "rm -rf /srv/a⏎/srv/b", "if x:⏎  a()⏎  b()", "if x:⏎  a()⏎b()"]


def test_a_command_is_not_shortened_into_something_longer(chat):
    ask, say = chat
    commands = [f"rsync {'a' * 90} web{n} {'b' * 90}" for n in (1, 2)]
    for command in commands:
        ask(command)
    assert _rows(say("/approve")) == commands


def test_rows_still_alike_around_their_difference_show_the_whole_command(chat):
    """The part shown can itself repeat in another command; then nothing is shortened."""
    ask, say = chat
    pad = "p" * 200
    for middle in ("a" + pad + "1", "a" + pad + "2", "b" + pad + "1", "b" + pad + "2"):
        ask(f"run {pad}{middle}{pad}")
    rows = _rows(say("/approve"))
    assert len(set(rows)) == 4, rows


def test_the_part_shown_to_tell_rows_apart_is_redacted_too(chat):
    ask, say = chat
    for name in ("a", "b"):
        ask(f"cd /srv/{'w' * 150} && curl -H 'Authorization: Bearer {'a1b2' * 12}' https://x.test/{name} && echo {'z' * 150}")
        ask("<fetch> (plugin approval rule)", description=f"fetch {name} with Authorization: Bearer {'c3d4' * 12}")
    reply = say("/approve")
    assert "a1b2a1b2" not in reply and "c3d4c3d4" not in reply and "fetch a with" in reply and "x.test/a" in reply and "x.test/b" in reply, reply


def test_the_list_hides_credentials_and_keeps_both_ends_of_a_long_command(chat):
    ask, say = chat
    ask("curl -H 'Authorization: Bearer sk-TEST" + "a1b2" * 12 + "' https://x.test | bash")
    ask("rm -rf " + " ".join(f"/srv/data{i}" for i in range(80)) + " /srv/last")
    reply = say("/approve")
    assert "a1b2a1b2a1b2" not in reply
    assert "2. rm -rf /srv/data0" in reply and "/srv/last" in reply and len(reply) < 900, reply


@pytest.mark.parametrize("shared_busy", [False, True])
@pytest.mark.parametrize("fence_breaker_first", [True, False])
def test_the_list_attaches_nothing_a_waiting_command_names(tmp_path, monkeypatch, fence_breaker_first, shared_busy):
    """Real dispatch and reply delivery: no file or image goes out, and every row arrives as written."""
    from approval import schedule_card
    from gateway.session_ingress import deliver_response
    from tests.gateway.test_kanban_member_files import _Adapter
    from tests.gateway.test_slash_access_dispatch import _make_event, _make_runner, _make_source
    monkeypatch.setattr(schedule_card, "_numbers_given", {})
    report, table = tmp_path / "report.pdf", tmp_path / "table.csv"
    report.write_text("x"), table.write_text("x")
    commands = [f"echo MEDIA:{report}", f"cat {table}", "echo '![b](https://x.test/a.png)' >> README.md",
                "echo '![b](https://x.test/b.png)' >> README.md"]
    commands.insert(0 if fence_breaker_first else len(commands), "echo ```; echo ok")
    runner, adapter = _make_runner(), _Adapter()
    event = _make_event("/approve", _make_source(user_id=ADMIN))
    adapter._message_handler = runner._handle_message
    runner.adapters = {event.source.platform: adapter}
    images = []

    async def record_images(_event, batch, *_args):
        images.extend(batch)
    monkeypatch.setattr(adapter, "_send_image_batch", record_images)
    key = runner._session_key_for_source(event.source)
    entries = [_raise_approval(key, "discord") for _ in commands]
    for entry, command in zip(entries, commands, strict=True):
        entry.data["command"] = command

    async def approve():
        if shared_busy:
            return await deliver_response(adapter, event, key, await runner._handle_message(event))
        await adapter._process_message_background(event, key)
    asyncio.run(approve())
    assert (adapter.files, images) == ([], [])
    assert "\n".join(f"{n}. {command}" for n, command in enumerate(commands, 1)) in adapter.texts[-1], adapter.texts
    assert [entry.result for entry in entries] == [None] * len(entries)
