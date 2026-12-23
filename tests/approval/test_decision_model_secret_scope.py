"""Profile isolation of the decision model: the bearer token and the model-down streak.

Under the multiplexing gateway each routed profile has its own secret scope and its own chats:
the bearer token must resolve through that scope rather than the process environment, and one
chat's unanswered streak must neither notify nor reset another chat's. Nothing here reaches the
network; the token helper and the streak counter are exercised directly.
"""

from __future__ import annotations

import pytest

from agent import secret_scope as ss
from approval import decision_model_notify
from approval.decision_model import _bearer_token

BASE_URL = "https://decision.example"
KEY_ENV = "OLLAMA_API_KEY"
CONFIG = {"base_url": BASE_URL, "auth": "always"}


@pytest.fixture(autouse=True)
def _reset_multiplex():
    """Ensure each test starts and ends with multiplexing off."""
    ss.set_multiplex_active(False)
    yield
    ss.set_multiplex_active(False)


def test_bearer_token_reads_process_env_without_multiplexing(monkeypatch):
    """Single-profile deployment: the process env is the fallback, as before."""
    monkeypatch.setenv(KEY_ENV, "env-token")
    assert _bearer_token(CONFIG, BASE_URL) == "env-token"


def test_bearer_token_ignores_process_env_when_scope_lacks_key(monkeypatch):
    """A routed profile without the key gets no header, even with the launch env holding one."""
    monkeypatch.setenv(KEY_ENV, "launch-profile-token")
    ss.set_multiplex_active(True)
    token = ss.set_secret_scope({"OTHER_KEY": "unrelated"})
    try:
        assert _bearer_token(CONFIG, BASE_URL) == ""
    finally:
        ss.reset_secret_scope(token)


def test_bearer_token_prefers_the_profile_scope_over_process_env(monkeypatch):
    """With the key in the routed scope, the scope value is used, not the process env's."""
    monkeypatch.setenv(KEY_ENV, "launch-profile-token")
    ss.set_multiplex_active(True)
    token = ss.set_secret_scope({KEY_ENV: "scoped-token"})
    try:
        assert _bearer_token(CONFIG, BASE_URL) == "scoped-token"
    finally:
        ss.reset_secret_scope(token)


def test_bearer_token_fails_closed_without_a_scope_under_multiplexing(monkeypatch):
    """Multiplexing on with no scope bound: the fail-closed raise reads as no token."""
    monkeypatch.setenv(KEY_ENV, "launch-profile-token")
    ss.set_multiplex_active(True)
    assert _bearer_token(CONFIG, BASE_URL) == ""


def test_unanswered_streak_is_per_chat():
    """Five failures on chat A do not fire or seed chat B's down notice."""
    decision_model_notify.reset_streak("chat-a")
    decision_model_notify.reset_streak("chat-b")
    try:
        fired_a = [decision_model_notify.note_result(False, "chat-a")
                   for _ in range(decision_model_notify.DOWN_AFTER)]
        assert fired_a == [False] * (decision_model_notify.DOWN_AFTER - 1) + [True]
        assert decision_model_notify.note_result(False, "chat-b") is False
        fired_b = [decision_model_notify.note_result(False, "chat-b")
                   for _ in range(decision_model_notify.DOWN_AFTER - 2)]
        assert fired_b == [False] * (decision_model_notify.DOWN_AFTER - 2)
        assert decision_model_notify.note_result(False, "chat-b") is True
    finally:
        decision_model_notify.reset_streak("chat-a")
        decision_model_notify.reset_streak("chat-b")


def test_a_success_resets_only_its_own_chat_streak():
    """Chat B's success leaves chat A's streak at four, so A's next failure is due."""
    decision_model_notify.reset_streak("chat-a")
    decision_model_notify.reset_streak("chat-b")
    try:
        for _ in range(decision_model_notify.DOWN_AFTER - 1):
            assert decision_model_notify.note_result(False, "chat-a") is False
        assert decision_model_notify.note_result(True, "chat-b") is False
        assert decision_model_notify.note_result(False, "chat-a") is True
    finally:
        decision_model_notify.reset_streak("chat-a")
        decision_model_notify.reset_streak("chat-b")


def test_the_shared_bucket_keeps_the_default_behavior():
    """Callers that pass no chat key share one bucket, firing at DOWN_AFTER as before."""
    decision_model_notify.reset_streak()
    try:
        results = [decision_model_notify.note_result(False)
                   for _ in range(decision_model_notify.DOWN_AFTER)]
        assert results == [False] * (decision_model_notify.DOWN_AFTER - 1) + [True]
        assert decision_model_notify.note_result(True) is False
        assert decision_model_notify.streak() == (0, 0)
    finally:
        decision_model_notify.reset_streak()


def test_streak_buckets_are_bounded():
    """Past the bucket cap the oldest chat key is dropped, not accumulated forever."""
    keys = [f"chat-{index}" for index in range(decision_model_notify._STREAK_LIMIT + 8)]
    try:
        for key in keys:
            decision_model_notify.note_result(False, key)
        assert len(decision_model_notify._STREAKS) <= decision_model_notify._STREAK_LIMIT
        assert keys[0] not in decision_model_notify._STREAKS
        assert keys[-1] in decision_model_notify._STREAKS
    finally:
        for key in keys:
            decision_model_notify.reset_streak(key)
