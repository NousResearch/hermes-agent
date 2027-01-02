"""Fast-path fixtures shared across tests/agent/.

Many tests in this directory exercise the retry/backoff paths in the
agent loop. Production code uses ``jittered_backoff(base_delay=5.0)``
with a ``while time.time() < sleep_end`` loop — a single retry test
spends 5+ seconds of real wall-clock time on backoff waits.

Mocking ``jittered_backoff`` to return 0.0 collapses the while-loop
to a no-op (``time.time() < time.time() + 0`` is false immediately),
which handles the most common case without touching ``time.sleep``.

We deliberately DO NOT mock ``time.sleep`` here — some tests
(test_interrupt_propagation, test_primary_runtime_restore, etc.) use
the real ``time.sleep`` for threading coordination or assert that it
was called with specific values. Tests that want to additionally
fast-path direct ``time.sleep(N)`` calls in production code should
monkeypatch ``run_agent.time.sleep`` locally (see
``test_anthropic_error_handling.py`` for the pattern).
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _fresh_structured_output_memo(monkeypatch):
    """The aux client remembers routes that rejected ``response_format`` for the whole process;
    a rejection recorded by one test must not strip the field from the next test's request."""
    from agent import auxiliary_structured_output
    monkeypatch.setattr(auxiliary_structured_output, "_REJECTED_ROUTES", set())


@pytest.fixture(autouse=True)
def _fresh_prompt_cache_misses(monkeypatch):
    """A keep-alive miss is remembered per session id for the process; test chats reuse ids."""
    from collections import OrderedDict

    from agent.prompt_cache_lifecycle import warmer
    monkeypatch.setattr(warmer, "_MISSED_ROUTES", OrderedDict())


@pytest.fixture(autouse=True)
def _fresh_network_probe_tables(monkeypatch):
    """Turns share one probe per hop and count reconnects per hop for the whole process; a check or a
    release window left by one test must not answer or stagger the next test's wait on the same hop."""
    from agent import turn_recovery_autorecover
    monkeypatch.setattr(turn_recovery_autorecover, "_PROBES", {})
    monkeypatch.setattr(turn_recovery_autorecover, "_RELEASES", {})


@pytest.fixture(autouse=True)
def _fast_retry_backoff(request, monkeypatch):
    """Short-circuit retry backoff for all tests in this directory.

    Tests that assert on the real backoff value opt out with
    ``@pytest.mark.real_retry_backoff``.
    """
    if request.node.get_closest_marker("real_retry_backoff"):
        return
    # The agent.turn_* retry paths import ``jittered_backoff`` lazily from
    # ``agent.retry_utils``; patch it there so rate-limit / invalid-response /
    # server-error retries don't burn real wall-clock seconds.
    from agent import retry_utils as _retry_utils
    monkeypatch.setattr(_retry_utils, "jittered_backoff", lambda *a, **k: 0.0)


@pytest.fixture
def fake_pool_store(monkeypatch):
    """Stand in for ``~/.hermes/auth.json`` so separate CredentialPool instances (separate processes in
    production) see each other's persisted writes without touching the real filesystem."""
    store: dict[str, list] = {}

    def _write(provider, entries, *, removed_ids=None, status_cleared_ids=None, token_bases=None):
        store[provider] = list(entries)

    def _read(provider=None):
        return dict(store) if provider is None else list(store.get(provider, []))

    monkeypatch.setattr("agent.credential_pool.pool.write_credential_pool", _write)
    monkeypatch.setattr("agent.credential_pool.pool.read_credential_pool", _read)
    monkeypatch.setattr("agent.credential_pool.seeding.read_credential_pool", _read)
    monkeypatch.setattr("agent.credential_pool.providers.read_credential_pool", _read)
    monkeypatch.setattr("agent.credential_pool.write_credential_pool", _write)
    return store
