"""Where a wake, a digest and a broken-watcher notice reach the user, end to end through the scheduler.

Only the default profile, the user's main Hermes, runs awareness. What it says is posted into its one
ongoing chat (the canonical ``Bot Chat``, created on first need) as its own message, never a turn, and
each message is an Inbox row; a profile with no Inbox client but a home channel gets the job output
there instead. A named profile (a Bot Mode bot) never runs a wake and refuses to start watching.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from awareness.posts import Post
from awareness import pipeline, queue
from awareness.session import AWARENESS_DATA_KEY, open_store

WAKE = "Hey, Dana needs your OK on the contract."
POST = Post(WAKE, "Dana needs your OK on the contract", "From Gmail", "Dana asks for a signature by 5pm")


def _session(store, session_id: str, source: str, title: str = "") -> None:
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    store.sessions.create(NewSession(session_id=SessionId(session_id), source=source))
    if title:
        store.sessions.set_title(session_id, title)


def _desktop_chat(store, session_id: str) -> None:
    """A chat as the canonical gateway stores Desktop's: ``source='local'``, created by ``desktop``."""
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    _session(store, session_id, "local")
    store.sessions.create(NewSession(session_id=SessionId(session_id), source="desktop"))


def _profile(monkeypatch, branch: str) -> None:
    """``desktop``: chatted with from Desktop, with a home channel too (the chat wins); ``home``: a home
    channel and a CLI chat; ``none``: neither (the chat, created on first need)."""
    monkeypatch.delenv("TELEGRAM_HOME_CHANNEL", raising=False)
    if branch in ("desktop", "home"):
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
        monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "4242")
    store = open_store()
    try:
        if branch == "desktop":
            _desktop_chat(store, "desktop-chat")
        if branch == "home":
            _session(store, "cli-chat", "cli")
    finally:
        store.close()


class _Authority:
    """A running authority: admits each delivery as a Bot Chat turn and settles it."""

    def __init__(self):
        self.messages: list[str] = []

    def owner(self, home):
        return dict(profile_home=str(Path(home).resolve()), session_id="bot-chat-1", canonical=True,
                    lease_id="authority-1", live_session_id="bot-chat-1")

    def deliver(self, home, params):
        from bots import live_delivery

        self.messages.append(params["message"])
        record = dict(status="settled", delivery_id=params["id"], profile_home=str(Path(home).resolve()),
                      session_id="bot-chat-1", message=params["message"], admission_id="adm-1",
                      reply="", error="", reason="")
        with live_delivery._locked(home) as root:
            live_delivery._write(root / f"{params['id']}.json", record)
        return record


def _deliver(monkeypatch, job: dict, output: str) -> tuple[list, list[str]]:
    """The scheduler's targets for the dispatched job and the Bot Chat turns its delivery admitted."""
    from bots import live_delivery
    from cron.scheduler_delivery import _deliver_result, _resolve_delivery_targets

    authority = _Authority()
    monkeypatch.setattr(live_delivery, "find_canonical_live_owner", authority.owner)
    monkeypatch.setattr(live_delivery, "authority_delivery", authority.deliver)
    targets = [(t["platform"], str(t["chat_id"])) for t in _resolve_delivery_targets(job)]
    if output and targets == [("bot-chat", "")]:
        assert _deliver_result(dict(job, execution_id="run-1"), output) is None
    return targets, authority.messages


def _rows() -> list:
    from cron.inbox_messages import list_messages
    from hermes_constants import get_hermes_home

    return list_messages(get_hermes_home())


def _job(runner: str) -> dict:
    job = pipeline._job(runner)
    assert job is not None
    return job


def _chat_marked(chat_id: str) -> bool:
    store = open_store()
    try:
        return bool((store.sessions.get(chat_id).model_config or {}).get(AWARENESS_DATA_KEY))
    finally:
        store.close()


@pytest.mark.parametrize("branch", ["desktop", "home", "none"])
def test_a_wake_is_a_message_in_the_hermes_chat_else_the_home_channel(monkeypatch, main_chat, branch):
    from cron.builtin_jobs import builtin_runner

    _profile(monkeypatch, branch)
    pipeline.ensure_pipeline_jobs()
    tick = _job(pipeline.TICK_RUNNER)
    monkeypatch.setattr(pipeline, "_ration_and_wake", lambda store, session_id, now: POST)
    monkeypatch.setattr(pipeline, "_triage_all", lambda store, session_id, now: None)
    runner = builtin_runner(tick["script"])
    assert runner is not None
    ok, output = runner(tick, None, None)
    delivered, turns = _deliver(monkeypatch, tick, output)
    assert ok and turns == []  # never a turn: the wake's words came from someone else's mail
    if branch == "home":
        assert output == WAKE and delivered == [("telegram", "4242")]
        assert main_chat.posts == [] and _rows() == []
        return
    assert output == "" and delivered == []
    assert main_chat.texts() == [WAKE]
    chat_id = main_chat.posts[0][0]
    rows = _rows()
    assert [(r.chat_title, r.headline, r.source, r.unread) for r in rows] == [
        ("Bot Chat", "Dana needs your OK on the contract", "From Gmail", True)]
    # The reply there is a turn over that mail: the chat now carries awareness data.
    assert _chat_marked(chat_id)


def test_a_wake_waits_for_the_chat_owner_and_is_posted_by_the_next_tick(monkeypatch, main_chat):
    """No gateway in this process to take the post: it waits, in order, and is never lost or filed elsewhere."""
    _profile(monkeypatch, "desktop")
    pipeline.ensure_pipeline_jobs()
    tick = _job(pipeline.TICK_RUNNER)
    monkeypatch.setattr(pipeline, "_triage_all", lambda store, session_id, now: None)
    monkeypatch.setattr(pipeline, "_ration_and_wake", lambda store, session_id, now: POST)
    main_chat.down = True
    assert pipeline.run_awareness_tick(job=tick) == ""
    assert main_chat.posts == [] and _rows() == []
    main_chat.down = False
    monkeypatch.setattr(pipeline, "_ration_and_wake", lambda store, session_id, now: None)
    assert pipeline.run_awareness_tick(job=tick) == ""
    assert main_chat.texts() == [WAKE] and len(_rows()) == 1
    # The Inbox row keeps triage's reason through the durable wait.
    assert [(r.source, r.reason) for r in _rows()] == [("From Gmail", "Dana asks for a signature by 5pm")]
    assert pipeline.run_awareness_tick(job=tick) == "" and main_chat.texts() == [WAKE]  # posted once


def test_an_inbox_row_names_a_reason_only_when_the_wake_had_one():
    from awareness.queue import ChangeSource, ChangeState, QueuedChange

    def item(reason):
        return QueuedChange(account="gmail@c1", app="gmail", item_id=reason or "x", kind="message", summary={},
                            received_at="", source=ChangeSource.pull, state=ChangeState.wake, reason=reason)

    assert pipeline._reason_of([item("Dana asks for a signature"), item("Dana asks for a signature")]) == \
        "Dana asks for a signature"
    assert pipeline._reason_of([item("a deadline"), item("an outage")]) == ""  # never pin one on the batch
    assert pipeline._reason_of([item("")]) == ""


def test_the_digest_and_a_broken_watcher_notice_are_their_own_messages_and_rows(monkeypatch, main_chat):
    from awareness import digest, notices

    _profile(monkeypatch, "desktop")
    pipeline.ensure_pipeline_jobs()
    monkeypatch.setattr(digest, "compose_digest", lambda data: ("Hey, two quiet emails waited for you.", True))
    queue.record_event("proposal", ref="Watch the build")
    job = _job(pipeline.DIGEST_RUNNER)
    ok, text = pipeline.run_digest_job(job, "")
    _targets, turns = _deliver(monkeypatch, job, text)
    assert ok and text == "" and turns == []
    assert main_chat.texts() == ["Hey, two quiet emails waited for you."]

    broken = [notices.WatcherIncident(incident_id="i1", account="gmail", error="gmail: sign-in expired",
                                      state="detected")]
    monkeypatch.setattr(notices, "due_watcher_notices", lambda: broken)
    monkeypatch.setattr(notices, "mark_told", lambda incidents: None)
    monkeypatch.setattr(pipeline, "_ration_and_wake", lambda store, session_id, now: None)
    monkeypatch.setattr(pipeline, "_triage_all", lambda store, session_id, now: None)
    tick = _job(pipeline.TICK_RUNNER)
    output = pipeline.run_awareness_tick(job=tick)
    _targets, turns = _deliver(monkeypatch, tick, output)
    assert output == "" and turns == []
    assert main_chat.texts()[1] == notices.notice_text(broken)
    assert [(r.headline, r.source) for r in _rows()] == [("Hermes can't check gmail", "Watching"),
                                                         ("Your digest", "Daily digest")]


def test_a_named_profile_never_wakes_and_refuses_to_start_watching(monkeypatch, main_chat):
    """Only main Hermes reaches out. A bot that was watching before stops for good (its jobs go) and says
    why; nothing moves to the default profile by itself."""
    from awareness.consent import MAIN_PROFILE_ONLY, WatchAccount, WatchRefused, refused_watches, set_watching
    from cron.jobs import list_jobs
    from hermes_cli.config import load_config, save_config
    from hermes_constants import get_hermes_home

    named = get_hermes_home() / "profiles" / "botty"
    named.mkdir(parents=True)
    (named / "profile.yaml").write_text("name: botty\nui_meta:\n  hermes-bots:\n    title: Botty\n")
    monkeypatch.setenv("HERMES_HOME", str(named))
    config = load_config()
    config.setdefault("tools", {}).setdefault("connectors", {})["watch"] = ["gmail"]  # saved by an older build
    save_config(config)
    pipeline.ensure_pipeline_jobs()
    assert pipeline._job(pipeline.TICK_RUNNER) is not None

    woke = []
    monkeypatch.setattr(pipeline, "_ration_and_wake", lambda store, session_id, now: woke.append(1) or POST)
    assert pipeline.run_awareness_tick(job=_job(pipeline.TICK_RUNNER)) == ""
    assert woke == [] and main_chat.posts == []
    assert pipeline._job(pipeline.TICK_RUNNER) is None and pipeline._job(pipeline.DIGEST_RUNNER) is None
    assert not [job for job in list_jobs(include_disabled=True) if "awareness" in str(job.get("script"))]
    assert [a.label for a in refused_watches()] == ["gmail"]
    with pytest.raises(WatchRefused, match="main Hermes"):
        set_watching(WatchAccount.parse("slack"), True)
    assert "default profile" in MAIN_PROFILE_ONLY


def test_a_bots_routine_result_is_an_inbox_row_that_finds_the_bots_reply(monkeypatch):
    """A bot's routine delivered to its Bot Chat (an admitted turn there) is indexed in that bot's Inbox,
    headlined by the routine's name, and points at the bot's reply to it."""
    from cron.inbox_messages import list_messages, locate
    from cron.scheduler_delivery import _deliver_to_bot_chat, bot_chat_message
    from hermes_constants import get_hermes_home
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    named = get_hermes_home() / "profiles" / "botty"
    named.mkdir(parents=True)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: named)
    authority = _Authority()
    monkeypatch.setattr("bots.live_delivery.find_canonical_live_owner", authority.owner)
    monkeypatch.setattr("bots.live_delivery.authority_delivery", authority.deliver)
    job = {"id": "job-w", "name": "Morning weather", "deliver": "bot-chat:botty", "execution_id": "run-1"}
    assert _deliver_to_bot_chat(job, "Sunny, 21C.", "botty") is None

    monkeypatch.setenv("HERMES_HOME", str(named))
    store = open_store()
    try:
        store.sessions.create(NewSession(session_id=SessionId("bot-chat-1"), source="local"))
        store.sessions.set_title("bot-chat-1", "Bot Chat")
        for row in ({"role": "user", "content": bot_chat_message(job, "Sunny, 21C.")},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                                                                          "function": {"name": "x", "arguments": "{}"}}]},
                    {"role": "assistant", "content": "It's sunny, 21C. No coat needed."}):
            reply = store.messages.append("bot-chat-1", NewMessage.from_live(row))
        [record] = list_messages(named)
        assert (record.headline, record.source, record.unread) == ("Morning weather", "Routine", True)
        assert locate(store, named, record) == ("bot-chat-1", int(reply))
    finally:
        store.close()


def test_a_post_a_worker_left_waiting_is_posted_by_the_gateways_drain(monkeypatch, main_chat):
    """A managed gateway runs the tick in a worker process, which cannot reach the chat's owner: the
    post waits durably and the owner's own process posts it after its next cron tick, once."""
    from cron.scheduler_provider import drain_awareness_posts

    _profile(monkeypatch, "desktop")
    pipeline.ensure_pipeline_jobs()
    tick = _job(pipeline.TICK_RUNNER)
    monkeypatch.setattr(pipeline, "_triage_all", lambda store, session_id, now: None)
    monkeypatch.setattr(pipeline, "_ration_and_wake", lambda store, session_id, now: POST)
    main_chat.down = True  # the worker
    assert pipeline.run_awareness_tick(job=tick) == ""
    assert main_chat.posts == []
    main_chat.down = False  # the gateway, after its tick
    drain_awareness_posts()
    drain_awareness_posts()
    assert main_chat.texts() == [WAKE] and len(_rows()) == 1


def test_two_flushes_at_once_never_post_one_message_twice_or_drop_another(monkeypatch, main_chat):
    """The tick, the digest and the drain each post what waits: a message one of them holds is never
    posted again by another, and one another adds meanwhile waits behind it instead of being erased."""
    from awareness import posts

    posted = []

    def inner(post, _post_id):
        posted.append(post.text)

    def outer(post, _post_id):
        # While this caller holds "first", a second caller flushes and adds "second".
        posts.flush(inner, [Post("second", "Second", "From Gmail")])
        posted.append(post.text)

    posts.enqueue([Post("first", "First", "From Gmail")])
    assert posts.flush(outer) == 1  # "second" waits behind "first", which this caller held
    assert posted == ["first"]
    assert posts.flush(inner) == 0
    assert posted == ["first", "second"]


def test_two_identical_routine_results_each_open_their_own_reply(monkeypatch):
    """Two fires with the same output, both listed only later: each Inbox row finds the reply to its
    own fire (the one written nearest its delivery), never both the newest."""
    from cron.inbox_messages import list_messages, locate, record_message
    from cron.scheduler_delivery import bot_chat_message
    from hermes_constants import get_hermes_home
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    home = get_hermes_home()
    job = {"id": "job-w", "name": "Morning weather"}
    prompt = bot_chat_message(job, "Sunny, 21C.")
    store = open_store()
    try:
        store.sessions.create(NewSession(session_id=SessionId("bot-chat-1"), source="local"))
        store.sessions.set_title("bot-chat-1", "Bot Chat")
        replies = []
        for day in ("Monday", "Tuesday"):
            store.messages.append("bot-chat-1", NewMessage.from_live({"role": "user", "content": prompt}))
            replies.append(int(store.messages.append(
                "bot-chat-1", NewMessage.from_live({"role": "assistant", "content": f"{day}: sunny, 21C."}))))
            record_message(home, chat_title="Bot Chat", session_id="", anchor_text=prompt, anchor_role="user",
                           headline=f"Morning weather ({day})", source="Routine")
        found = {r.headline: locate(store, home, r)[1] for r in list_messages(home)}
        assert found == {"Morning weather (Monday)": replies[0], "Morning weather (Tuesday)": replies[1]}
    finally:
        store.close()



def test_a_post_whose_admission_was_not_confirmed_is_replayed_not_doubled(main_chat):
    """The owner admitted the post but the confirmation was lost (a timeout): the row waits and is
    posted again under the same identity (its post id), which the admission replays."""
    from awareness import posts
    from awareness.pipeline import flush_posts
    from awareness.session import open_store

    main_chat.lose_reply = True
    store = open_store()
    try:
        flush_posts(store, [Post("Prod is down", "Prod is down", "From Gmail")])
        assert posts.waiting_count() == 1 and main_chat.texts() == ["Prod is down"]
        flush_posts(store)
    finally:
        store.close()
    assert posts.waiting_count() == 0 and main_chat.texts() == ["Prod is down"]
    assert len(main_chat.admitted) == 1 and next(iter(main_chat.admitted)).startswith("awareness-post:")


def test_a_replayed_post_keeps_its_reason_and_lists_once(main_chat):
    """The composite of both lanes: the post is admitted under its own id (replay-safe, #165747) and
    triage's reason rides it to the Inbox (#165938). A lost confirmation replays the same admission;
    the Inbox lists the message once, with its source and reason."""
    from awareness import posts
    from awareness.pipeline import flush_posts
    from awareness.session import open_store

    main_chat.lose_reply = True
    store = open_store()
    try:
        flush_posts(store, [Post("Prod is down", "Prod is down", "From Gmail", "the on-call page is for you")])
        flush_posts(store)
    finally:
        store.close()
    assert posts.waiting_count() == 0 and main_chat.texts() == ["Prod is down"] and len(main_chat.admitted) == 1
    assert [(r.headline, r.source, r.reason) for r in _rows()] == [
        ("Prod is down", "From Gmail", "the on-call page is for you")]


def test_a_replayed_post_keeps_its_one_inbox_record_and_its_read_state(main_chat):
    """A post indexed for the Inbox and then posted again under the same identity (the worker died
    before the waiting row was cleared) replays the chat message and the Inbox record alike: one
    record, still read if the user read it; a different post is its own record."""
    from cron.inbox_messages import list_messages, mark_read
    from hermes_constants import get_hermes_home

    from awareness.session import open_store, post_to_main_chat

    home = get_hermes_home().resolve()
    store = open_store()
    try:
        assert post_to_main_chat(store, "Prod is down", headline="Prod is down", source="From Gmail", post_id="p1") is None
        [record] = list_messages(home)
        mark_read(home, record.record_id)
        assert post_to_main_chat(store, "Prod is down", headline="Prod is down", source="From Gmail", post_id="p1") is None
        assert [(m.record_id, m.unread) for m in list_messages(home)] == [(record.record_id, False)]
        assert post_to_main_chat(store, "Prod is down", headline="Prod is down", source="From Gmail", post_id="p2") is None
    finally:
        store.close()
    assert len(list_messages(home)) == 2 and main_chat.texts() == ["Prod is down", "Prod is down"]


def test_an_unconfirmed_post_is_retried_on_its_first_chat_after_the_title_moved(main_chat):
    """The admission landed unconfirmed, then the canonical title moved off the Bot Chat (moved aside,
    so the next delivery mints a new title holder) before the retry: the retry still goes to the chat
    it was admitted on and is replayed there, never a second message in the new title holder; the
    waiting row clears and its Inbox row points at the original chat, which carries the awareness mark."""
    from cron.inbox_messages import list_messages
    from hermes_constants import get_hermes_home

    from awareness import posts
    from awareness.pipeline import flush_posts
    from awareness.session import carries_awareness_data, open_store

    main_chat.lose_reply = True
    store = open_store()
    try:
        flush_posts(store, [Post("Prod is down", "Prod is down", "From Gmail")])
        [(first, _)] = main_chat.posts
        assert store.sessions.retitle_canonical_bot_chat(first, f"Bot Chat (telegram {first})")
        flush_posts(store)
        [record] = list_messages(get_hermes_home().resolve())
        assert record.session_id == first and carries_awareness_data(store, first)
    finally:
        store.close()
    assert posts.waiting_count() == 0 and main_chat.posts == [(first, "Prod is down")]
    assert main_chat.chats == {first}  # no new Bot Chat minted for the retry
