"""Lifetime warning for the forever-interval-to-human-chat receipt shape.

A bare duration schedule (``"8m"``) parses as a recurring interval and ``repeat=None``
means forever — an intended one-shot verifier typed without ``in`` keeps delivering to the
creating chat every 8 minutes until it is removed (the origin incident: a Telegram DM
received one message every 8 minutes until manual removal). The create/update receipt warns
on exactly that shape — interval kind + forever repeat + delivery resolving to a human chat
— and never rewrites the job. The warning is inert for one-shots, finite repeats, cron
expressions, local-only jobs, and machine surfaces (bot-chat, inbox, room), which cannot
spam a person.
"""

import json

import pytest

from gateway.session_context import clear_session_vars, set_session_vars


@pytest.fixture
def temp_cron_home(tmp_path, monkeypatch):
    from cron import jobs as cron_jobs

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.ensure_dirs()
        yield tmp_path


def _create(**kw):
    from tools.cronjob_tools import cronjob

    return json.loads(cronjob(action="create", prompt="check the thing", **kw))


def _update(job_id, **kw):
    from tools.cronjob_tools import cronjob

    return json.loads(cronjob(action="update", job_id=job_id, **kw))


def _lifetime_notes(result):
    return [n for n in (result.get("guidance") or []) if "repeats forever" in n]


def _human_chat_session():
    """A push-capable messaging session: an origin is captured and deliver=origin resolves."""
    return set_session_vars(platform="telegram", chat_id="-100123456", session_key="tg",
                            async_delivery=True)


def test_bare_interval_to_human_chat_warns_and_does_not_rewrite_the_job(temp_cron_home):
    tokens = _human_chat_session()
    try:
        result = _create(schedule="8m", deliver="origin")
    finally:
        clear_session_vars(tokens)
    assert result["success"] is True
    notes = _lifetime_notes(result)
    assert len(notes) == 1
    assert "every 8m" in notes[0]
    assert "telegram:-100123456" in notes[0]
    # The fix syntax is named, and the warning is inert guidance: the stored job keeps
    # the forever-interval shape the caller asked for.
    assert "'in 30m'" in notes[0]
    assert result["repeat"] == "forever"
    assert result["job"]["schedule"] == "every 8m"


def test_oneshot_is_silent(temp_cron_home):
    tokens = _human_chat_session()
    try:
        result = _create(schedule="in 30m", deliver="origin")
    finally:
        clear_session_vars(tokens)
    assert result["success"] is True
    assert result["repeat"] == "once"
    assert _lifetime_notes(result) == []


def test_finite_repeat_is_silent(temp_cron_home):
    tokens = _human_chat_session()
    try:
        result = _create(schedule="8m", repeat=3, deliver="origin")
    finally:
        clear_session_vars(tokens)
    assert result["success"] is True
    assert _lifetime_notes(result) == []


def test_cron_expression_is_silent(temp_cron_home):
    """An explicit cron expression states its own recurring intent; the bare-interval
    confusability that the warning targets does not apply."""
    tokens = _human_chat_session()
    try:
        result = _create(schedule="0 9 * * *", deliver="origin")
    finally:
        clear_session_vars(tokens)
    assert result["success"] is True, result.get("error")
    assert _lifetime_notes(result) == []


def test_local_and_machine_surfaces_are_silent(temp_cron_home):
    assert _lifetime_notes(_create(schedule="8m", deliver="local")) == []
    assert _lifetime_notes(_create(schedule="8m", deliver="bot-chat:")) == []
    assert _lifetime_notes(_create(schedule="8m", deliver="inbox")) == []


def test_update_flipping_schedule_to_bare_interval_warns(temp_cron_home):
    tokens = _human_chat_session()
    try:
        created = _create(schedule="in 30m", deliver="origin")
        assert _lifetime_notes(created) == []
        updated = _update(created["job_id"], schedule="8m")
    finally:
        clear_session_vars(tokens)
    assert updated["success"] is True
    notes = _lifetime_notes(updated)
    assert len(notes) == 1
    assert "telegram:-100123456" in notes[0]


def test_resolution_failure_stays_silent(temp_cron_home, monkeypatch):
    """Delivery resolution can be unavailable outside a gateway context; the warning must
    fail open (no false warning, no raised error) like the neighbouring notices."""
    from cron import scheduler

    def _boom(job, **kw):
        raise RuntimeError("resolution unavailable")

    monkeypatch.setattr(scheduler, "_resolve_delivery_targets", _boom)
    result = _create(schedule="8m", deliver="telegram:5555")
    assert result["success"] is True
    assert _lifetime_notes(result) == []
