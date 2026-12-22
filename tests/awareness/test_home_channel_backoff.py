"""A home channel that keeps refusing is retried within bounds, through the scheduler, losing nothing.

A post whose send provably delivered nothing is handed over again by the next run, then only after a
growing wait; each run hands over a bounded batch, never only retried posts while a new one waits; and
what a failed send proved is kept on the post itself, so a later failed send of another post (which
moves the job's one record of that proof) neither drops it nor sends it anywhere but its own chat.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

from awareness import pipeline, posts, queue
from tests.awareness.test_home_channel_retry import OFFLINE, _fire, _home, _Telegram


def _keep(*texts: str) -> None:
    """Posts kept for the home channel as it resolves now, the way a run keeps them."""
    home = pipeline._home_of(pipeline.Target("telegram"))
    with queue.transaction() as conn:
        posts.enqueue_in(conn, [posts.Post(text) for text in texts], home)


def _clock(monkeypatch) -> list[float]:
    now = [time.time()]
    monkeypatch.setattr(posts, "time", SimpleNamespace(time=lambda: now[0]))
    return now


def _sent(send: _Telegram, text: str) -> list[str]:
    return [chat for chat, body in send.sent if text in body]


def test_a_long_outage_cannot_overflow_the_retry_delay():
    assert posts.retry_delay(2048) == posts.RETRY_CAP_SECONDS


def test_a_persistently_refused_post_backs_off_and_survives_another_posts_failure(monkeypatch):
    _home(monkeypatch)
    pipeline.ensure_pipeline_jobs()
    now = _clock(monkeypatch)
    _keep("Hey, Dana needs your OK.")
    send = _Telegram(OFFLINE, OFFLINE, OFFLINE)
    _fire(pipeline.TICK_RUNNER, send)
    _fire(pipeline.TICK_RUNNER, send)  # the first retry: the very next run
    _fire(pipeline.TICK_RUNNER, send)  # refused twice: it waits now
    assert _sent(send, "Dana") == ["4242", "4242"]
    # The home channel moves and a new post's send there provably fails too: the job's record of the
    # proof now names that run, not the one that last held Dana's post.
    _home(monkeypatch, chat="9999")
    _keep("Hey, Ana sent photos.")
    _fire(pipeline.TICK_RUNNER, send)
    assert _sent(send, "Ana") == ["9999"] and len(send.sent) == 3
    now[0] += posts.retry_delay(2) + 1
    for _ in range(4):
        _fire(pipeline.TICK_RUNNER, send)
    assert _sent(send, "Dana") == ["4242"] * 3  # retried once more, to its own chat, then delivered
    assert _sent(send, "Ana") == ["9999", "9999"]
    with queue.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM awareness_posts").fetchone()[0] == 0


def test_each_run_hands_over_a_bounded_batch_and_new_posts_are_never_starved(monkeypatch):
    _home(monkeypatch)
    pipeline.ensure_pipeline_jobs()
    _clock(monkeypatch)
    old = [f"old post {i}." for i in range(posts.HOME_BATCH + 1)]
    _keep(*old)
    send = _Telegram(OFFLINE)
    _fire(pipeline.TICK_RUNNER, send)
    assert [text in send.sent[0][1] for text in old] == [True] * posts.HOME_BATCH + [False]
    _keep("new post.")
    for _ in range(3):
        _fire(pipeline.TICK_RUNNER, send)
    # Retried posts fill the batch save its last slot, which the oldest new post takes; the rest follow.
    second = send.sent[1][1]
    assert all(text in second for text in old[:-2]) and old[-1] in second and old[-2] not in second
    assert old[-2] in send.sent[2][1] and "new post." in send.sent[2][1]
    assert len(send.sent) == 3  # every post delivered exactly once after its refused attempt
    for text in (*old, "new post."):
        assert len(_sent(send, text)) == (2 if text in old[:-1] else 1)
