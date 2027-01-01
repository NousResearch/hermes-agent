"""A persisted Codex session must not loop on 401 ``token_expired`` when the credential is fine.

Issue #88510: the Codex backend rejects a stale replayed ``encrypted_content`` blob with the
auth signature (401 ``token_expired``), so a resumed session failed on every prompt while a
fresh session on the same bearer worked. ``recover_after_classification`` must strip cached
``codex_reasoning_items`` and retry once, exactly like the 400 ``invalid_encrypted_content``
path — ahead of the credential pool and the one-shot OAuth refresh, so a session-state problem
never burns a refresh token or benches healthy pool entries; a 401 without cached reasoning is
a real expiry and stays on the credential path.
"""
from __future__ import annotations

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_recovery import recover_after_classification
from agent.turn_retry_state import TurnRetryState

_TOKEN_EXPIRED = "Provided authentication token is expired. Please try signing in again."


class _Codex401(Exception):
    def __init__(self, code: str | None = "token_expired"):
        super().__init__(f"HTTP 401: {_TOKEN_EXPIRED}")
        self.status_code = 401
        self.message = _TOKEN_EXPIRED
        err = {"message": _TOKEN_EXPIRED, "type": "invalid_request_error"}
        if code:
            err["code"] = code
        self.body = {"error": err}


class _Agent:
    """Codex OAuth agent whose refresh path yields the same token (nothing to adopt)."""

    log_prefix = ""
    provider = "openai-codex"
    api_mode = "codex_responses"
    base_url = "https://chatgpt.com/backend-api/codex"
    model = "gpt-5.3-codex"
    api_key = "same-bearer"
    _codex_reasoning_replay_enabled = True
    _codex_reasoning_replay_rejected = False

    def __init__(self):
        self.refresh_calls = 0

    def _recover_with_credential_pool(self, **kwargs):
        return False, False

    def _try_refresh_codex_client_credentials(self, *, force=True):
        self.refresh_calls += 1
        return False

    def _extract_api_error_context(self, error):
        from agent.agent_runtime_helpers import extract_api_error_context
        return extract_api_error_context(error)

    def _disable_codex_reasoning_replay(self, messages=None, **kwargs):
        from run_agent import AIAgent
        return AIAgent._disable_codex_reasoning_replay(self, messages, **kwargs)

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _cached_history(n: int = 2):
    return [
        {"role": "assistant", "content": f"answer {i}",
         "codex_reasoning_items": [{"type": "reasoning", "id": f"rs_{i}", "encrypted_content": "gAAA" * 8}]}
        for i in range(n)
    ]


def _recover(agent, err, retry, messages):
    classified = classify_api_error(err, provider=agent.provider, model=agent.model)
    assert classified.reason == FailoverReason.auth  # never reclassified
    return recover_after_classification(
        agent, err, classified, retry, status_code=401,
        error_context=agent._extract_api_error_context(err), messages=messages, api_messages=list(messages),
    )


def test_token_expired_strips_cached_reasoning_once_before_the_credential_path():
    agent, retry, messages = _Agent(), TurnRetryState(), _cached_history()

    retried, _ = _recover(agent, _Codex401(), retry, messages)

    assert retried is True
    assert agent.refresh_calls == 0  # no refresh token burned on a session-state problem
    # First rejection: only the stale blobs go; blobs minted from now on keep replaying.
    assert agent._codex_reasoning_replay_enabled is True
    assert not any("codex_reasoning_items" in m for m in messages)
    # A second identical 401 in the same turn is a real auth failure: refresh once, no second strip.
    assert _recover(agent, _Codex401(), retry, messages) == (False, False)
    assert agent.refresh_calls == 1
    # A later turn rejecting its own fresh blobs means the route cannot round-trip them: replay off.
    assert _recover(agent, _Codex401(), TurnRetryState(), _cached_history()) == (True, False)
    assert agent._codex_reasoning_replay_enabled is False


@pytest.mark.parametrize("err, history", [
    (_Codex401(), []),                       # real expiry: nothing cached to strip
    (_Codex401(code=None), _cached_history()),  # generic 401: not the token_expired signature
])
def test_token_expired_without_cached_reasoning_stays_on_auth_path(err, history):
    agent, retry = _Agent(), TurnRetryState()

    assert _recover(agent, err, retry, history) == (False, False)
    assert agent.refresh_calls == 1
    assert agent._codex_reasoning_replay_enabled is True
    assert retry.invalid_encrypted_content_retry_visit is None


def test_repeated_invalid_encrypted_content_disables_reasoning_replay():
    from agent.turn_recovery_codex import _recover_stale_codex_reasoning

    class _Transport:
        @staticmethod
        def drop_unverified_replay(*message_lists):
            return 0

    agent, retry = _Agent(), TurnRetryState()
    agent._get_transport = lambda: _Transport()
    messages = _cached_history(1)

    assert _recover_stale_codex_reasoning(
        agent, retry, messages, [m.copy() for m in messages], allow_second_rejection=True,
    ) is True
    assert agent._codex_reasoning_replay_enabled is True
    assert not any("codex_reasoning_items" in message for message in messages)

    # The retry still advertises reasoning.encrypted_content in `include`; a second rejection
    # must spend the next recovery rung even though the stale history items are already gone.
    assert _recover_stale_codex_reasoning(agent, retry, messages, [], allow_second_rejection=True) is True
    assert agent._codex_reasoning_replay_enabled is False


def test_pooled_token_expired_strips_cached_reasoning_before_benching_entries():
    """A stale blob is a session-state problem: the strip must run before the pool benches
    every healthy entry (STATUS_EXHAUSTED) over a 401 the credentials did not cause."""
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import CredentialPool, PooledCredential

    agent, retry, messages = _Agent(), TurnRetryState(), _cached_history()
    entries = [
        PooledCredential(provider="openai-codex", id=f"acct-{i}", label=f"acct-{i}", auth_type="oauth",
                         priority=i, source=f"acct-{i}", access_token=token)
        for i, token in enumerate(["same-bearer", "other-bearer"])
    ]
    pool = CredentialPool("openai-codex", entries)
    agent._credential_pool = pool
    agent._recover_with_credential_pool = lambda **kw: recover_with_credential_pool(agent, **kw)

    retried, recovered_with_pool = _recover(agent, _Codex401(), retry, messages)

    assert (retried, recovered_with_pool) == (True, False)
    assert not any("codex_reasoning_items" in m for m in messages)
    assert [e.last_status for e in pool.entries()] == [None, None]  # nobody benched
