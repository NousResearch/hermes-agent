"""A background review a live turn supersedes is owed to that turn's end, never dropped."""
import threading
import types

import pytest

import run_agent
from agent.background_review import (
    _BackgroundReviewRun, cancel_background_review_for_live_turn, finish_background_review_run, with_owed_background_review,
)


def _agent(monkeypatch):
    import agent.review_idle_queue as riq
    monkeypatch.setattr(riq, "review_targets_managed_local", lambda a, cfg: False)
    return types.SimpleNamespace(_REVIEW_REQUEUE_MAX_ATTEMPTS=3)


def _finish_review(agent, cancelled):
    run = _BackgroundReviewRun()
    run.owed_scope = (True, False)
    if cancelled:
        run.cancel()
    finish_background_review_run(agent, run)


def test_superseded_review_is_owed_until_a_review_spawns(monkeypatch):
    agent = _agent(monkeypatch)
    _finish_review(agent, cancelled=True)

    # The superseding turn triggered only a skill review: it also runs the owed memory one.
    assert with_owed_background_review(agent, False, True) == (True, True)
    # That turn could not review (interrupted, no reply): the next turn still owes it.
    assert with_owed_background_review(agent, False, False) == (True, False)

    spawned = []
    monkeypatch.setattr("agent.background_review.prepare_background_review_run", lambda a: _BackgroundReviewRun())
    monkeypatch.setattr("agent.background_review.spawn_background_review_thread",
                        lambda *a, **k: spawned.append(k) or ((lambda: None), ""))
    monkeypatch.setattr(run_agent.threading, "Thread", lambda **k: types.SimpleNamespace(start=lambda: None))
    run_agent.AIAgent._spawn_background_review_now(agent, [], review_memory=True)
    assert spawned and with_owed_background_review(agent, False, False) == (False, False)


def test_a_review_that_ran_owes_nothing(monkeypatch):
    agent = _agent(monkeypatch)
    _finish_review(agent, cancelled=False)
    assert with_owed_background_review(agent, False, False) == (False, False)


def test_only_live_turn_preemption_creates_review_debt(monkeypatch):
    """Stopping or closing a session must not schedule the stopped review on its next turn."""
    for reason, expected in (("background review superseded", True), ("session interrupted", False), ("session ended", False)):
        agent = _agent(monkeypatch)
        run = agent._background_review_run = _BackgroundReviewRun()
        run.owed_scope = (True, False)
        run.request_done.set()  # the canceller does not wait here; the worker acknowledges below
        cancel_background_review_for_live_turn(agent, tool_reason=reason)
        finish_background_review_run(agent, run)
        assert with_owed_background_review(agent, False, False) == (expected, False), reason


def test_the_debt_is_visible_as_soon_as_the_live_turn_is_released(monkeypatch):
    """The worker still closes its clients after acknowledging the cancel. A quick last message ended in
    that window, saw no debt, and the review waited for a message that never came."""
    agent = _agent(monkeypatch)
    started, cleaned_up = threading.Event(), threading.Event()

    def spawn(agent, _messages, *, review_run, **_):
        def target():
            started.set()
            review_run.cancel_requested.wait(10)
            finish_background_review_run(agent, review_run)
            cleaned_up.wait(10)
        return target, ""

    monkeypatch.setattr("agent.background_review.spawn_background_review_thread", spawn)
    agent._maybe_requeue_preempted_review = types.MethodType(run_agent.AIAgent._maybe_requeue_preempted_review, agent)
    run_agent.AIAgent._spawn_background_review_now(agent, [], review_memory=True)
    try:
        assert started.wait(10)
        cancel_background_review_for_live_turn(agent)
        assert with_owed_background_review(agent, False, False) == (True, False)
    finally:
        cleaned_up.set()


def test_a_review_cut_off_after_a_model_reply_is_not_replayed(monkeypatch):
    """It may already have written, and replaying it on every turn of a fast conversation never ends."""
    from agent import background_review as br
    for replies, owed in ((0, True), (1, False)):
        agent = _agent(monkeypatch)
        run = _BackgroundReviewRun()
        run.owed_scope = (True, False)

        def cut_off(run=run, **_):
            run.cancel()

        fork = types.SimpleNamespace(session_api_calls=replies, run_conversation=cut_off, release_clients=lambda: None)
        monkeypatch.setattr(br, "build_cache_parity_fork", lambda *a, fork=fork, **k: (fork, {}, False))
        monkeypatch.setattr(br, "_review_tool_whitelist", lambda *a: (set(), set()))
        br._run_review_fork(agent, [], "p", None, run, br._ReviewForkState(), review_memory=True)
        assert with_owed_background_review(agent, False, False) == (owed, False), replies


@pytest.mark.parametrize("answer, turns, prompt, owed_if_cancelled", [
    ("No.", 2, None, (False, False)),
    ("no", 10, "MEMORY", (True, False)),  # memory's own review is due as well
    ("yes", 2, "SKILLS", (True, True)),
    ("", 2, "SKILLS", (True, True)),
    (TimeoutError(), 2, "SKILLS", (True, True)),
])
def test_the_users_messages_decide_whether_the_review_runs(monkeypatch, answer, turns, prompt, owed_if_cancelled):
    """Only a clear no skips it, and a skipped review counts as done: a turn that starts right after owes nothing."""
    from agent import background_review as br
    asked, reviewed, prefs, overrides = [], [], {}, {}

    def call_llm(**kwargs):
        asked.append(kwargs)
        if isinstance(answer, Exception):
            raise answer
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=answer))])

    def review(agent, _messages, prompt, _cfg, run, *_a, **_k):
        reviewed.append(prompt)
        run.cancel()

    agent = _agent(monkeypatch)
    vars(agent).update(
        _user_turn_count=turns, _memory_nudge_interval=10, _MEMORY_REVIEW_PROMPT="MEMORY", _SKILL_REVIEW_PROMPT="SKILLS",
        _session_db=None, session_id="s", _current_main_runtime=dict,
        _strip_think_blocks=lambda text: text, memory_notifications="off")
    monkeypatch.setattr("agent.auxiliary_client.call_llm", call_llm)
    monkeypatch.setattr(br, "_parent_can_emit_tool_calls", lambda _agent: True)
    monkeypatch.setattr(br, "_resolve_review_runtime", lambda *_: {**dict.fromkeys(("provider", "model", "base_url", "api_key", "api_mode"), "x"),
                                                                  "request_overrides": overrides, "routed": False})
    monkeypatch.setattr("agent.chat_completion_helpers._provider_preferences_for_agent", lambda _agent: prefs)
    monkeypatch.setattr(br, "_run_review_fork", review)
    messages = [{"role": "user", "content": "write it"}, {"role": "assistant", "content": "SECRET WORK"}, {"role": "user", "content": "thanks"}]
    for ask_first in (True, False):
        run = _BackgroundReviewRun()
        run.owed_scope = (True, True)
        br.spawn_background_review_thread(
            agent, messages, review_memory=True, review_skills=True, task_cfg={}, review_run=run, ask_first=ask_first)[0]()
        if ask_first:
            run.cancel()
            assert reviewed == ([prompt] if prompt else [])
            assert with_owed_background_review(agent, False, False) == owed_if_cancelled
    assert len(asked) == 1 and len(reviewed) == (2 if prompt else 1)  # a review that is due anyway asks nothing
    assert asked[0]["messages"][0]["content"].endswith("\n\n- write it\n- thanks")
    # Limits the user set for their requests do not reach this call, so it is not made and the review runs.
    for limits in (prefs, overrides):
        limits["data_collection"] = "deny"
        assert not br._user_taught_nothing(agent, messages, {}, None, None)
        limits.clear()
    assert len(asked) == 1
