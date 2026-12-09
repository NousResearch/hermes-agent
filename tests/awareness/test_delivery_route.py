"""Where a wake, a digest and a broken-watcher notice reach the user, end to end through the scheduler:
a Bot Mode bot says it in its canonical Bot Chat (cron's ``bot-chat`` lane); any other profile files it
to the Inbox when a client reads one, else sends it to the first home channel, else files it to the
Inbox anyway."""

from __future__ import annotations

from pathlib import Path

import pytest

from awareness import pipeline, queue
from awareness.session import AWARENESS_SESSION_ID, open_store

WAKE = "Dana needs your OK on the contract."


def _session(store, session_id: str, source: str, title: str = "") -> None:
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    store.sessions.create(NewSession(session_id=SessionId(session_id), source=source))
    if title:
        store.sessions.set_title(session_id, title)


def _desktop_chat(store, session_id: str, title: str = "") -> None:
    """A chat as the canonical gateway stores Desktop's: ``source='local'``, created by ``desktop``."""
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    _session(store, session_id, "local", title)
    store.sessions.create(NewSession(session_id=SessionId(session_id), source="desktop"))


def _profile(monkeypatch, branch: str) -> None:
    """``bot_chat``: a named Bot Mode bot that Desktop also talks to and that has a home channel (Bot
    Chat wins over both); ``default_bot_chat``: the default profile with the same Bot Chat (Bot Mode
    gave the main Hermes one) and a Desktop chat; ``named_not_bot``: a named profile with a chat titled
    Bot Chat that Bot Mode does not manage; ``inbox``: a profile chatted with from Desktop that also
    has a home channel; ``home``: a home channel and a CLI chat; ``none``: neither."""
    from hermes_constants import get_hermes_home

    monkeypatch.delenv("TELEGRAM_HOME_CHANNEL", raising=False)
    if branch in ("bot_chat", "named_not_bot"):
        named = get_hermes_home() / "profiles" / "botty"
        named.mkdir(parents=True)
        if branch == "bot_chat":
            (named / "profile.yaml").write_text("name: botty\nui_meta:\n  hermes-bots:\n    title: Botty\n")
        monkeypatch.setenv("HERMES_HOME", str(named))
    if branch in ("bot_chat", "default_bot_chat", "inbox", "home"):
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
        monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "4242")
    store = open_store()
    try:
        if branch in ("bot_chat", "default_bot_chat", "named_not_bot", "inbox"):
            _desktop_chat(store, "desktop-chat")
        if branch == "home":
            _session(store, "cli-chat", "cli")
        if branch in ("bot_chat", "default_bot_chat", "named_not_bot"):
            _desktop_chat(store, "bot-chat-1", "Bot Chat")
    finally:
        store.close()


class _Authority:
    """The bot's running authority: admits each delivery as a Bot Chat turn and settles it."""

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


def _filed_to_inbox() -> bool:
    from cron.inbox import INBOX_MARKER

    store = open_store()
    try:
        return AWARENESS_SESSION_ID in store.sessions.recent_model_config_key_ids(INBOX_MARKER, 20)
    finally:
        store.close()


def _bot_posts(monkeypatch, error=None) -> list:
    """What the tick posted into Bot Chat through the owner's note door (no turn)."""
    from gateway import session_cron

    posts: list = []

    def post(home, chat_id, text, *, diagnostic=False, as_bot=False):
        posts.append((chat_id, text, as_bot))
        return error
    monkeypatch.setattr(session_cron, "deliver_to_local_chat", post)
    return posts


# branch -> (job output, scheduler targets, filed to the Inbox)
EXPECTED = {
    "bot_chat": (False, [], False),
    "default_bot_chat": (False, [], True),
    "named_not_bot": (False, [], True),
    "inbox": (False, [], True),
    "home": (True, [("telegram", "4242")], False),
    "none": (False, [], True),
}


@pytest.mark.parametrize("branch", list(EXPECTED))
def test_a_wake_reaches_the_bot_chat_else_the_inbox_else_the_home_channel(monkeypatch, branch):
    from cron.builtin_jobs import builtin_runner

    _profile(monkeypatch, branch)
    pipeline.ensure_pipeline_jobs()
    tick = _job(pipeline.TICK_RUNNER)
    monkeypatch.setattr(pipeline, "_ration_and_wake", lambda store, session_id, now: WAKE)
    monkeypatch.setattr(pipeline, "_triage_all", lambda store, session_id, now: None)

    posts = _bot_posts(monkeypatch)
    runner = builtin_runner(tick["script"])
    assert runner is not None
    ok, output = runner(tick, None, None)
    speaks, targets, filed = EXPECTED[branch]
    assert ok and output == (WAKE if speaks else "")
    delivered, turns = _deliver(monkeypatch, tick, output)
    assert delivered == targets
    assert _filed_to_inbox() == filed
    assert turns == []  # never a bot turn: the wake's words came from someone else's mail
    # The bot's own chat gets the wake as the bot's posted message, nowhere else.
    assert posts == ([("bot-chat-1", WAKE, True)] if branch == "bot_chat" else [])


def test_a_bot_whose_gateway_is_elsewhere_files_the_wake_to_its_inbox(monkeypatch):
    """No owner in this process can post the note: the wake is filed to the Inbox, still no turn."""
    _profile(monkeypatch, "bot_chat")
    pipeline.ensure_pipeline_jobs()
    tick = _job(pipeline.TICK_RUNNER)
    monkeypatch.setattr(pipeline, "_ration_and_wake", lambda store, session_id, now: WAKE)
    monkeypatch.setattr(pipeline, "_triage_all", lambda store, session_id, now: None)
    posts = _bot_posts(monkeypatch, error="local chat bot-chat-1: no gateway in this process owns its session")
    assert pipeline.run_awareness_tick(job=tick) == ""
    assert len(posts) == 1 and _filed_to_inbox()


def _job(runner: str) -> dict:
    job = pipeline._job(runner)
    assert job is not None
    return job


def test_a_bot_s_digest_and_broken_watcher_notice_go_to_its_bot_chat(monkeypatch):
    from awareness import digest, notices

    _profile(monkeypatch, "bot_chat")
    pipeline.ensure_pipeline_jobs()
    monkeypatch.setattr(digest, "compose_digest", lambda data: ("Your morning digest: 2 quiet emails.", True))
    queue.record_event("proposal", ref="Watch the build")
    job = _job(pipeline.DIGEST_RUNNER)
    posts = _bot_posts(monkeypatch)
    ok, text = pipeline.run_digest_job(job, "")
    _targets, turns = _deliver(monkeypatch, job, text)
    assert ok and text == "" and turns == []
    assert len(posts) == 1 and "Your morning digest" in posts[0][1] and posts[0][2] is True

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
    assert len(posts) == 2 and notices.notice_text(broken) in posts[1][1]
