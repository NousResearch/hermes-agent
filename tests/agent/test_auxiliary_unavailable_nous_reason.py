"""The goal judge names a Nous auxiliary auth failure instead of an opaque judge error (#42177).

``_resolve_nous_runtime_api`` swallows the Nous resolver's ``AuthError`` so the ladder can fall
back; the failure must still reach the operator (one WARNING) and the goal-loop status line.
"""
import logging

import pytest

import hermes_yaml as yaml

import agent.auxiliary_unavailable as unavailable
from hermes_cli.auth_constants import AuthError


def _reset(monkeypatch):
    monkeypatch.setattr(unavailable, "_last_nous_detail", None)
    monkeypatch.setattr(unavailable, "_warned_nous_details", set())


def test_goal_judge_reason_names_nous_auth_failure_and_still_fails_open(tmp_path, monkeypatch):
    """Real judge_goal → call_llm → ladder with goal_judge pinned to nous and no Nous login."""
    _reset(monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "nous", "default": "test-model"},
        "auxiliary": {"goal_judge": {"provider": "nous", "model": "test-model"}},
    }), encoding="utf-8")
    from hermes_cli.goals import judge_goal

    verdict, reason, parse_failed, wait_directive, judge_errored = judge_goal(
        "ship the fix", "edited the file and ran the tests", timeout=5)

    assert (verdict, parse_failed, wait_directive, judge_errored) == ("continue", False, None, True)
    assert reason.startswith("goal_judge auxiliary client unavailable: Nous Portal runtime credentials unavailable:")
    assert "hermes model" in reason, reason
    assert "judge error" not in reason


def test_nous_credential_failure_is_remembered_and_warned_once(caplog, monkeypatch):
    _reset(monkeypatch)
    exc = AuthError("Invalid refresh token", provider="nous", code="invalid_grant", relogin_required=True)
    with caplog.at_level(logging.WARNING, logger="agent.auxiliary_unavailable"):
        detail = unavailable.record_nous_credential_failure(exc)
        unavailable.record_nous_credential_failure(exc)

    assert detail.startswith("Nous Portal runtime credentials unavailable: ")
    assert "invalid_grant" in detail and "hermes model" in detail
    assert unavailable.nous_credential_failure_detail() == detail
    assert sum(detail in rec.getMessage() for rec in caplog.records) == 1
    unavailable.clear_nous_credential_failure()
    assert unavailable.nous_credential_failure_detail() is None


def test_never_logged_in_is_debug_but_a_dead_credential_warns(caplog, monkeypatch, tmp_path):
    """The auto-route walk resolves Nous on every pass; users who never chose Nous must not be nagged."""
    _reset(monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    not_logged_in = AuthError("Hermes is not logged into Nous Portal.", provider="nous", relogin_required=True)
    dead = AuthError("Invalid refresh token", provider="nous", code="invalid_grant", relogin_required=True)
    with caplog.at_level(logging.DEBUG, logger="agent.auxiliary_unavailable"):
        quiet = unavailable.record_nous_credential_failure(not_logged_in)
        loud = unavailable.record_nous_credential_failure(dead)

    levels = {rec.levelno for rec in caplog.records if quiet in rec.getMessage()}
    assert levels == {logging.DEBUG}, caplog.records
    assert {rec.levelno for rec in caplog.records if loud in rec.getMessage()} == {logging.WARNING}
    assert "hermes model" in quiet  # the goal judge still gets the remediation text


def test_never_logged_in_vision_walk_logs_no_nous_warning(caplog, monkeypatch, tmp_path):
    """The vision auto chain's Nous step (real resolver, no Nous login) must log no WARNING.

    The resolver raises "not logged in" WITH ``code=nous_auth_missing``; the walk then reaches the
    ``_try_nous`` and ``resolve_provider_client`` summaries too, so all three sites are covered.
    """
    _reset(monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from agent.auxiliary_client import resolve_provider_client

    with caplog.at_level(logging.DEBUG):
        assert resolve_provider_client("nous", None, is_vision=True) == (None, None)

    assert "not logged into Nous Portal" in (unavailable.nous_credential_failure_detail() or "")
    warned = [rec.getMessage() for rec in caplog.records if rec.levelno >= logging.WARNING and "Nous" in rec.getMessage()]
    assert warned == []


def _unreadable_auth_store(provider):
    raise OSError("auth.json unreadable")


@pytest.mark.parametrize("state_reader", [
    lambda provider: {"tokens": {"access_token": "stale"}},
    _unreadable_auth_store,
], ids=["stored-login", "unreadable-store"])
def test_dead_credential_with_missing_code_still_warns(caplog, monkeypatch, state_reader):
    """A ``nous_auth_missing*`` code still warns when a login is stored, or the store can't be read."""
    _reset(monkeypatch)
    monkeypatch.setattr("hermes_cli.auth.get_provider_auth_state", state_reader)
    dead = AuthError("Session expired and no refresh token is available.", provider="nous",
                     code="nous_auth_missing_refresh_token", relogin_required=True)

    with caplog.at_level(logging.DEBUG, logger="agent.auxiliary_unavailable"):
        detail = unavailable.record_nous_credential_failure(dead)

    levels = {rec.levelno for rec in caplog.records if detail in rec.getMessage()}
    assert levels == {logging.WARNING}, caplog.records
