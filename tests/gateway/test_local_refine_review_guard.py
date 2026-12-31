"""A cold ``/refine`` review belongs to the session, not to its throwaway side agent (T7).

The resident agent's review is fenced by one per-agent guard: a second ``/refine`` is refused while
it runs, and the session's next turn cancels it. The cold path builds a fresh side agent per call,
so its guard must live on the session (``LiveSession.review``) for both to hold. The real refine body,
review-run handshake, canceller and ``SessionAuthority._execute_claimed`` run; agent construction,
review inference and the admitted turn are stubbed.
"""
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests.waiting import wait_until


def _stub_refine(monkeypatch, refine, live, sid, review):
    from gateway import session_tui_side, session_policy, session_local_recovery
    from agent import background_review
    from run_agent import AIAgent
    authority = SimpleNamespace(profile_id='p', sessions={sid: live},
        persistence=SimpleNamespace(messages=SimpleNamespace(
            read_conversation=lambda *a, **k: [SimpleNamespace(as_openai_message=lambda: {'role': 'user', 'content': 'h'})])))
    monkeypatch.setattr(refine, '_local_session', lambda r, s: (authority, live))
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda r, s: object())
    monkeypatch.setattr(session_local_recovery, 'transcript_target', lambda a, r: sid)
    monkeypatch.setattr(session_tui_side, '_side_scope', lambda *a: nullcontext())

    def side_agent(*args, **kwargs):
        agent = object.__new__(AIAgent)
        agent.session_id = kwargs.get('session_id')
        agent.valid_tool_names = set()
        return agent
    monkeypatch.setattr(session_tui_side, '_side_agent', side_agent)
    monkeypatch.setattr(background_review, 'spawn_background_review_thread',
                        lambda agent, *a, review_run=None, **k: (lambda: review(agent, review_run), ''))
    monkeypatch.setattr(background_review, '_interrupt_background_review', lambda *a, **k: None)
    threads = []

    def spawn(a, r, t, e, body, **kw):
        thread = threading.Thread(target=body, daemon=True)
        threads.append(thread)
        thread.start()
    monkeypatch.setattr(session_tui_side, '_spawn', spawn)
    return threads


@pytest.mark.asyncio
async def test_second_cold_refine_while_one_runs_is_refused(monkeypatch):
    refine = pytest.importorskip('gateway.session_refine')
    from agent.background_review import finish_background_review_run
    from gateway.session_authority import LiveSession
    sid = 'refine-guard-dup'
    live = LiveSession(SimpleNamespace(chat_id=sid), 'route')
    release, started = threading.Event(), []

    def review(agent, run):
        started.append(run)
        release.wait(10)
        finish_background_review_run(agent, run)
    threads = _stub_refine(monkeypatch, refine, live, sid, review)
    try:
        first = await refine.refine_local_session(object(), live.source, None)
        wait_until(lambda: started, what='the first review started')
        second = await refine.refine_local_session(object(), live.source, None)
    finally:
        release.set()
        for thread in threads:
            thread.join(10)
    assert 'Reviewing this conversation' in first, first
    # Deduped, as the resident agent's guard does (``_spawn_background_review`` returns early).
    assert len(started) == 1, ('a second /refine started another review', second)


@pytest.mark.asyncio
async def test_new_turn_cancels_the_cold_refine_review(monkeypatch):
    refine = pytest.importorskip('gateway.session_refine')
    from agent.background_review import finish_background_review_run
    from gateway import session_finite
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_contract import SessionRef
    sid = 'refine-guard-turn'
    live = LiveSession(SimpleNamespace(chat_id=sid), 'route')
    started, outcome = [], {}

    def review(agent, run):
        assert run.begin_request(agent)
        started.append(run)
        outcome['cancelled'] = run.cancel_requested.wait(5)
        finish_background_review_run(agent, run)
    threads = _stub_refine(monkeypatch, refine, live, sid, review)

    async def turn(authority, ref, row):
        outcome['turn_saw_review_done'] = started[0].request_done.is_set()
        return 'ok'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', turn)
    try:
        await refine.refine_local_session(object(), live.source, None)
        wait_until(lambda: started, what='the review started')
        owner = SimpleNamespace(executing={})
        result = await SessionAuthority._execute_claimed(owner, SessionRef('p', sid), live, {'admission_id': 'a'})
    finally:
        for thread in threads:
            thread.join(10)
    assert result == ('ok', 'completed'), result
    assert outcome.get('cancelled') is True, 'the new turn left the cold /refine review running'
    assert outcome['turn_saw_review_done'], 'the turn started before the review acknowledged'


@pytest.mark.asyncio
async def test_local_refine_prepares_media_before_acknowledging(monkeypatch, tmp_path):
    """Every attachment is built into native parts before the reply (and ``on_start``) acknowledges
    it: one file that cannot be prepared refuses the whole review, and the prepared parts are what
    the review sends."""
    import base64
    refine = pytest.importorskip('gateway.session_refine')
    from agent import background_review as br
    from gateway.session_authority import LiveSession
    sid = 'refine-media-prepare'
    live = LiveSession(SimpleNamespace(chat_id=sid), 'route')
    threads = _stub_refine(monkeypatch, refine, live, sid, lambda agent, run: None)
    seen = []
    monkeypatch.setattr(br, 'spawn_background_review_thread',
                        lambda agent, *a, review_run=None, media=None, **k: (
                            lambda: (seen.append(media), br.finish_background_review_run(agent, review_run)), ''))
    monkeypatch.setattr(br, '_resolve_review_runtime', lambda agent, task_cfg=None: {
        'provider': 'p', 'model': 'm', 'api_mode': 'chat_completions', 'routed': False})
    monkeypatch.setattr(br, '_review_media_modes', lambda *a, **k: dict.fromkeys(br._NATIVE_MEDIA_KINDS, 'native'))
    image = tmp_path / 'a.png'
    image.write_bytes(base64.b64decode(
        'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='))
    acked = []
    try:
        refused = await refine.refine_local_session(
            object(), live.source, 'f', on_start=lambda: acked.append(1),
            media=[(str(image), 'image/png'), (str(tmp_path / 'gone.png'), 'image/png')])
        for thread in threads:
            thread.join(10)
        assert 'gone.png' in refused and not acked and not seen, refused
        ok = await refine.refine_local_session(object(), live.source, 'f', on_start=lambda: acked.append(1),
                                               media=[(str(image), 'image/png')])
    finally:
        for thread in threads:
            thread.join(10)
    assert 'Reviewing this conversation' in ok and acked == [1], ok
    assert len(seen) == 1 and isinstance(seen[0], br.PreparedReviewMedia) and seen[0].parts
