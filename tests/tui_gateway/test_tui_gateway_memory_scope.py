"""Gateway memory scope for legacy-backend resumes (#128675).

The legacy dashboard backend builds its agent in ``tui_gateway/agent_factory``: before the fix it
passed no ``gateway_session_key``, so resuming a messaging-origin conversation filed memories under
the runtime TUI session id instead of the durable messaging identity, and the user's gateway-scoped
memories were not found. These tests pin the factory's resolution against a REAL store
(``open_persistence``, not an explicit ``get_session`` stub), covering the eager build (a dedicated
profile handle), the deferred launch-profile build (``session_db=None`` → the shared launch store),
a local row without a messaging key, an unknown id, and a failing store read.
"""

import logging
import types

from tui_gateway import server


def _make_store(tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    return open_persistence(profile_scope(home=tmp_path), eager=True)


def _seed_session(store, session_id, source, **fields):
    from tests.fixtures.storage_seed import seed_session
    return seed_session(store, session_id, source, **fields)


def _stub_make_agent_env(monkeypatch):
    """The same isolation the server test file's ``_setup_make_agent_mocks`` applies, so the build
    stays offline and never reaches for the real Hermes home."""
    monkeypatch.setattr(server, "_load_cfg", dict)
    monkeypatch.setattr(server, "_resolve_startup_runtime", lambda: ("test-model", None))
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda requested=None, target_model=None: {
            "provider": None,
            "base_url": None,
            "api_key": None,
            "api_mode": None,
            "command": None,
            "args": None,
            "credential_pool": None,
        },
    )
    monkeypatch.setattr(server, "_load_tool_progress_mode", lambda: "off")
    monkeypatch.setattr(server, "_load_reasoning_config", lambda model="": None)
    monkeypatch.setattr(server, "_load_service_tier", lambda: None)
    monkeypatch.setattr(server, "_load_enabled_toolsets", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "_get_db", lambda: None)
    monkeypatch.setattr(server, "_agent_cbs", lambda sid: {})


def _capture_make_agent_kwargs(monkeypatch) -> dict:
    """Stub AIAgent so ``_make_agent`` records the kwargs it was built with."""
    captured = {}

    def fake_agent(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(model=kwargs.get("model"))

    _stub_make_agent_env(monkeypatch)
    monkeypatch.setattr("run_agent.AIAgent", fake_agent)
    return captured


def test_eager_resume_passes_the_stored_messaging_session_key(tmp_path, monkeypatch):
    """Eager resume (dedicated profile store, agent_callbacks/_resume_eager shape): the agent must be
    built with the messaging identity the stored row carries, not the runtime TUI session id."""
    store = _make_store(tmp_path)
    try:
        _seed_session(store, "stored-session-id", "telegram", session_key="telegram-chat-key")
        captured = _capture_make_agent_kwargs(monkeypatch)
        server._make_agent("sid1", "runtime-key", session_id="stored-session-id", session_db=store)
        assert captured["gateway_session_key"] == "telegram-chat-key"
    finally:
        store.close()


def test_local_session_without_a_messaging_key_resolves_none(tmp_path, monkeypatch):
    """A local session's row carries no ``session_key``: a clean lookup, no exception, no scope."""
    store = _make_store(tmp_path)
    try:
        _seed_session(store, "stored-local-id", "tui")
        captured = _capture_make_agent_kwargs(monkeypatch)
        server._make_agent("sid2", "runtime-key", session_id="stored-local-id", session_db=store)
        assert captured["gateway_session_key"] is None
    finally:
        store.close()


def test_deferred_launch_profile_resume_resolves_the_key_through_the_launch_store(tmp_path, monkeypatch):
    """Deferred first-prompt build on the launch profile (session_registry._start_agent_build shape):
    the builder passes ``session_db=None``; the factory must still resolve the key through the shared
    launch store it falls back to — the case the pre-fix guard skipped."""
    store = _make_store(tmp_path)
    try:
        _seed_session(store, "stored-session-id", "telegram", session_key="telegram-chat-key")
        captured = _capture_make_agent_kwargs(monkeypatch)
        # The bound copy runs with server globals, as the deferred builder does in production.
        kwargs = server._deferred_build_agent_kwargs({"resume_session_id": "stored-session-id"}, None)
        assert kwargs["session_db"] is None and kwargs["session_id"] == "stored-session-id"
        monkeypatch.setattr(server, "_get_db", lambda: store)
        server._make_agent("sid3", "runtime-key", persistence=None, **kwargs)
        assert captured["gateway_session_key"] == "telegram-chat-key"
        assert captured["session_db"] is store
    finally:
        store.close()


def test_unknown_session_id_resolves_none_without_raising(tmp_path, monkeypatch):
    """A resume of an id the store does not know must not break the build: None, no exception."""
    store = _make_store(tmp_path)
    try:
        _seed_session(store, "other-row", "telegram", session_key="telegram-chat-key")
        captured = _capture_make_agent_kwargs(monkeypatch)
        server._make_agent("sid4", "runtime-key", session_id="no-such-session", session_db=store)
        assert captured["gateway_session_key"] is None
    finally:
        store.close()


def test_failing_store_read_is_logged_and_resolves_none(tmp_path, caplog):
    """A failing lookup stays visible (warning with its traceback) and still resolves to None — a
    silent swallow would leave the memory provider unscoped again, which is the original bug."""
    store = _make_store(tmp_path)
    store.close()  # a handle used after close raises on the read
    with caplog.at_level(logging.WARNING, logger="tui_gateway.server"):
        assert server._session_gateway_key("stored-session-id", store) is None
    assert "gateway session key lookup failed for stored-session-id" in caplog.text
