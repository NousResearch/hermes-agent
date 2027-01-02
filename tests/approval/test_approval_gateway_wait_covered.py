"""A session/always answer releases the other waiting prompts its saved grant covers, and no others."""

import threading
from contextlib import nullcontext

import pytest

from agent.subagents.routes import delegated_profile_scope
from approval import context as approval_context
from approval import gate as mod
from approval import gateway_wait as wait_mod
from approval import schedule_card
from approval.context import reset_current_session_key, set_current_session_key
from approval.prompt import request_elicitation_consent
from tests.waiting import wait_until

SESSION_KEY = "approval-covered-waiters"


@pytest.fixture
def waiting(monkeypatch):
    """``start(name, ask)`` runs *ask* on its own agent thread; prompts and results are recorded."""
    mod._gateway_queues.clear()
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 60)
    monkeypatch.setattr(approval_context, "_fire_approval_hook", lambda name, **kw: None)
    for name, value in (("HERMES_GATEWAY_SESSION", "1"), ("HERMES_EXEC_ASK", "1"), ("HERMES_SESSION_KEY", SESSION_KEY)):
        monkeypatch.setenv(name, value)
    notified: list[dict] = []
    results: dict[str, object] = {}
    threads: list[threading.Thread] = []
    mod.register_gateway_notify(SESSION_KEY, notified.append)

    def start(name, ask, scope=nullcontext):
        def run():
            token = set_current_session_key(SESSION_KEY)
            try:
                with scope():
                    results[name] = ask()
            finally:
                reset_current_session_key(token)

        threads.append(threading.Thread(target=run, daemon=True))
        threads[-1].start()

    yield start, notified, results
    mod.resolve_gateway_approval(SESSION_KEY, "deny", resolve_all=True)
    for thread in threads:
        thread.join(10)
    mod.unregister_gateway_notify(SESSION_KEY)
    mod.clear_session(SESSION_KEY)
    mod._gateway_queues.clear()


def _pending() -> list[str]:
    return [a["command"] for a in mod.list_gateway_approvals(SESSION_KEY)]


def _answer(notified, command, choice="session"):
    request_id = next(d["request_id"] for d in notified if d["command"] == command)
    assert mod.resolve_gateway_approval(SESSION_KEY, choice, request_id=request_id) == 1


def _command(command):
    return lambda: mod.check_all_command_guards(command, "local")


def test_session_answer_releases_covered_prompts_and_their_followers(waiting, monkeypatch):
    start, notified, results = waiting
    following = threading.Event()
    follow = wait_mod._await_coalesced_leader
    monkeypatch.setattr(wait_mod, "_await_coalesced_leader", lambda *a: (following.set(), follow(*a))[1])
    first, second, uncovered = "rm -rf /srv/app/build-a", "rm -rf /srv/app/build-b", "git reset --hard"
    for command in (first, second, uncovered):
        start(command, _command(command))
    wait_until(lambda: len(notified) == 3, what="three prompts")
    start("identical to second", _command(second))
    assert following.wait(10)

    _answer(notified, first)
    wait_until(lambda: len(results) == 3, what="the covered prompts and the follower to settle")
    assert all(result["approved"] for result in results.values())
    assert _pending() == [uncovered] and len(notified) == 3


def test_a_grant_never_releases_another_mcp_tool_profile_or_schedule_card(waiting, tmp_path):
    start, notified, results = waiting
    for name, tool in (("read 1", "read"), ("read 2", "read"), ("write", "write")):
        start(name, lambda name=name, tool=tool: request_elicitation_consent(name, "d", remember_key=f"mcp:srv/{tool}"))
    start("home", _command("rm -rf /srv/a"))
    start("routed", _command("rm -rf /srv/b"), scope=lambda: delegated_profile_scope(tmp_path / "coder"))
    for name in ("jobs 1", "jobs 2"):  # each card's answer also picks its jobs
        start(name, lambda name=name: schedule_card.ask_schedule_card(
            display_target=name, description="d", pattern_key="cron_create", kind="schedule", once_only=False,
            jobs=[{"index": 1, "name": "a", "summary": "s"}]))
    wait_until(lambda: len(notified) == 7, what="seven prompts")

    _answer(notified, "read 1")
    _answer(notified, "rm -rf /srv/a")
    _answer(notified, "jobs 1")
    wait_until(lambda: {"read 1", "read 2", "home", "jobs 1"} <= set(results), what="the covered prompts to settle")
    assert results["read 2"] == "accept"
    assert sorted(_pending()) == ["jobs 2", "rm -rf /srv/b", "write"]


def test_an_answer_landing_after_the_deadline_check_still_releases(waiting, monkeypatch):
    start, notified, results = waiting
    poll = wait_mod._poll_event
    monkeypatch.setattr(wait_mod, "_poll_event", lambda *a, **kw: (poll(*a, **kw), "timeout")[1])
    for command in ("rm -rf /srv/a", "rm -rf /srv/b"):
        start(command, _command(command))
    wait_until(lambda: len(notified) == 2, what="two prompts")
    _answer(notified, "rm -rf /srv/a")
    wait_until(lambda: len(results) == 2, what="both commands to settle")
    assert all(result["approved"] for result in results.values())
