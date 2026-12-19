"""A session/always answer settles the other prompts still waiting that its grant covers."""

import threading

from tests.waiting import wait_until
from approval import context as approval_context
from approval import gate as mod
from approval import gateway_wait as wait_mod
from approval.context import reset_current_session_key, set_current_session_key

SESSION_KEY = "approval-covered-waiters"


def _guard(monkeypatch):
    mod._gateway_queues.clear()
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(wait_mod._ctx, "_fire_approval_hook", lambda name, **kw: None)
    monkeypatch.setattr(wait_mod._ctx, "_get_approval_timeout", lambda: 60)
    for name, value in (("HERMES_GATEWAY_SESSION", "1"), ("HERMES_EXEC_ASK", "1"), ("HERMES_SESSION_KEY", SESSION_KEY)):
        monkeypatch.setenv(name, value)
    notified: list[dict] = []
    mod.register_gateway_notify(SESSION_KEY, notified.append)
    results: dict[str, dict] = {}

    def run(command):
        token = set_current_session_key(SESSION_KEY)
        try:
            results[command] = mod.check_all_command_guards(command, "local")
        finally:
            reset_current_session_key(token)

    return notified, results, run


def test_session_answer_settles_waiting_prompts_it_covers(monkeypatch):
    notified, results, run = _guard(monkeypatch)
    covered = ["rm -rf /srv/app/build-a", "rm -rf /srv/app/build-b"]
    # A key the session grant does not cover, so it must stay waiting.
    uncovered = "git reset --hard"
    threads = [threading.Thread(target=run, args=(c,), daemon=True) for c in [*covered, uncovered]]
    try:
        for thread in threads:
            thread.start()
        wait_until(lambda: len(notified) == 3, what="three prompts")
        first = next(d for d in notified if d["command"] == covered[0])
        other = next(d for d in notified if d["command"] == uncovered)
        assert not set(other["pattern_keys"]) <= set(first["pattern_keys"])
        assert mod.resolve_gateway_approval(SESSION_KEY, "session", request_id=first["request_id"]) == 1
        wait_until(lambda: len(results) == 2, what="the covered prompts to settle")
        assert all(results[c]["approved"] for c in covered)
        assert [a["command"] for a in mod.list_gateway_approvals(SESSION_KEY)] == [uncovered]
    finally:
        mod.resolve_gateway_approval(SESSION_KEY, "deny", resolve_all=True)
        for thread in threads:
            thread.join(10)
        mod.unregister_gateway_notify(SESSION_KEY)
        mod.clear_session(SESSION_KEY)
        mod._gateway_queues.clear()
    assert results[uncovered]["approved"] is False
