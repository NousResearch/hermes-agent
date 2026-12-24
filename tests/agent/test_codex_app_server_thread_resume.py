"""#100531 — the codex app-server thread survives an AIAgent rebuild (API-server restart, per-request agents).

``CodexAppServerSession`` keeps the codex thread id in memory only, so every new ``AIAgent`` for the same
Hermes session used to ``thread/start`` an empty thread while Hermes' own transcript continued. The runtime
now publishes ``codex_thread_id`` into the session row's ``model_config`` once the turn's projected rows are
durable, the next agent for that session issues ``thread/resume`` for it, and a stored id codex cannot hand
back fails closed: fresh thread, binding dropped, one status-rail notice.
"""

from pathlib import Path

import pytest

from agent.transports import codex_app_server_session as session_mod
from agent.transports.codex_app_server import CodexAppServerError
from agent.transports.codex_app_server_session import CodexAppServerSession, TurnResult
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session

SID = "sess-codex-restart"


class _WireClient:
    """Minimal app-server stand-in: answers thread/start with a fresh id, thread/resume with the requested
    id (or refuses ids in ``dead``), and records every JSON-RPC method it saw."""

    dead: set[str] = set()
    instances: "list[_WireClient]" = []
    counter = 0

    def __init__(self, **kwargs):
        self.requests: list[tuple[str, dict]] = []
        _WireClient.instances.append(self)

    def initialize(self, **kwargs):
        return {}

    def request(self, method, params=None, timeout=30.0):
        params = params or {}
        self.requests.append((method, params))
        if method == "thread/resume":
            if params["threadId"] in _WireClient.dead:
                raise CodexAppServerError(code=-32600, message=f"no rollout found for thread id {params['threadId']}")
            return {"thread": {"id": params["threadId"]}}
        _WireClient.counter += 1
        return {"thread": {"id": f"thread-{_WireClient.counter}"}}

    def close(self):
        pass


def _agent(db, **kwargs):
    from run_agent import AIAgent
    agent = AIAgent(api_key="stub", base_url=kwargs.pop("base_url", "https://stub.invalid"),
                    provider=kwargs.pop("provider", "openai"), api_mode="codex_app_server",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, persistence=db, session_id=SID, **kwargs)
    agent._spawn_background_review = lambda **kw: None
    return agent


def _run_turn(self, user_input, **kwargs):
    return TurnResult(final_text=f"echo {user_input}", thread_id=self._thread_id, turn_id="turn-1",
                      projected_messages=[{"role": "assistant", "content": f"echo {user_input}"}])


def test_rebuilt_agent_resumes_the_stored_codex_thread_and_an_unresumable_one_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(session_mod, "CodexAppServerClient", _WireClient)
    monkeypatch.setattr(CodexAppServerSession, "run_turn", _run_turn)
    _WireClient.instances, _WireClient.dead, _WireClient.counter = [], set(), 0
    db = open_persistence(profile_scope(home=Path(tmp_path)))
    try:
        # Process 1: first turn publishes the binding only after the transcript is durable.
        first = _agent(db)
        assert first.run_conversation("Remember the word amber.")["completed"]
        assert db.sessions.get_model_config_value(SID, "codex_thread_id") == "thread-1"
        assert [r["content"] for r in transcript_rows(db, SID)][-1] == "echo Remember the word amber."

        # Process 2 (restart): a new AIAgent for the same session resumes that thread before turn/start.
        notices: list[str] = []
        def status_callback(kind, message):  # the lifecycle rail every surface renders; other kinds are noise
            if kind == "lifecycle":
                notices.append(str(message))
        second = _agent(db)
        second.status_callback = status_callback
        assert second.run_conversation("Which word?", conversation_history=[])["completed"]
        assert [m for m, _ in _WireClient.instances[1].requests] == ["thread/resume"]
        assert _WireClient.instances[1].requests[0][1]["threadId"] == "thread-1"
        assert notices == []

        # Control: the stored thread is gone on the codex side -> fresh thread, binding rotated, one notice.
        _WireClient.dead = {"thread-1"}
        third = _agent(db)
        third.status_callback = status_callback
        assert third.run_conversation("And now?", conversation_history=[])["completed"]
        assert [m for m, _ in _WireClient.instances[2].requests] == ["thread/resume", "thread/start"]
        assert db.sessions.get_model_config_value(SID, "codex_thread_id") == "thread-2"
        assert notices == ["Codex thread could not be resumed; starting a new one."]
    finally:
        db.close()


@pytest.mark.parametrize("restored_label", ["new-relay", "custom:new-relay"])
def test_rebuilt_named_route_starts_a_new_thread_on_provider_change(monkeypatch, tmp_path, restored_label):
    import hermes_cli.runtime_provider as rp

    # Model the installed Codex contract: it rejects a provider change on resume, but resumes the
    # saved provider when modelProvider was omitted. Neither access nor credentials are emulated.
    class ProviderAwareClient(_WireClient):
        providers = {}

        def request(self, method, params=None, timeout=30.0):
            if method == "thread/resume" and params.get("modelProvider") not in (
                    None, self.providers[params["threadId"]]):
                self.requests.append((method, params))
                raise CodexAppServerError(code=-32600, message="Cannot change model provider on resume")
            result = super().request(method, params, timeout)
            if method == "thread/start":
                self.providers[result["thread"]["id"]] = params.get("modelProvider")
            return result

    monkeypatch.setattr(rp, "load_config", lambda: {"providers": {
        "old-relay": {"api": "https://old.example/v1"},
        "new-relay": {"api": "https://new.example/v1"},
    }})
    monkeypatch.setattr(session_mod, "CodexAppServerClient", ProviderAwareClient)
    monkeypatch.setattr(CodexAppServerSession, "run_turn", _run_turn)
    monkeypatch.setattr(_WireClient, "instances", [])
    monkeypatch.setattr(_WireClient, "dead", set())
    monkeypatch.setattr(_WireClient, "counter", 0)
    with open_persistence(profile_scope(home=tmp_path)) as db:
        first = _agent(db, provider="custom", requested_provider="old-relay", base_url="https://old.example/v1")
        assert first.run_conversation("Remember amber.")["completed"]
        old_id = db.sessions.get_model_config_value(SID, "codex_thread_id")
        assert ProviderAwareClient.providers[old_id] == "old-relay"

        route = dict(provider=restored_label, requested_provider="new-relay", base_url="https://new.example/v1/")
        second = _agent(db, **route)
        history = [{"role": "user", "content": "Remember amber."},
                   {"role": "assistant", "content": "echo Remember amber."}]
        assert second.run_conversation("Which word?", conversation_history=history)["completed"]
        new_id = db.sessions.get_model_config_value(SID, "codex_thread_id")
        assert old_id != new_id
        (resume, resume_params), (start, start_params) = _WireClient.instances[1].requests
        assert (resume, start) == ("thread/resume", "thread/start")
        assert resume_params["threadId"] == old_id
        assert resume_params["modelProvider"] == start_params["modelProvider"] == "new-relay"
        assert "Remember amber." in start_params["developerInstructions"]

        third = _agent(db, **route)
        assert third.run_conversation("Still here?", conversation_history=[])["completed"]
        (method, params), = _WireClient.instances[2].requests
        assert (method, params["threadId"], params["modelProvider"]) == ("thread/resume", new_id, "new-relay")


@pytest.mark.parametrize("provider", ["custom", "new-relay"])
def test_named_codex_route_refuses_mismatched_endpoint(monkeypatch, provider):
    from types import SimpleNamespace

    from agent.codex_runtime import _codex_model_provider
    import hermes_cli.runtime_provider as rp

    monkeypatch.setattr(rp, "load_config", lambda: {"providers": {"new-relay": {"api": "https://new.example/v1"}}})
    agent = SimpleNamespace(provider=provider, requested_provider="new-relay", base_url="https://old.example/v1")
    with pytest.raises(ValueError, match="does not match the active route endpoint"):
        _codex_model_provider(agent)


@pytest.mark.parametrize("provider,requested_provider", [
    ("new-relay", "new-relay"), ("custom:new-relay", "new-relay"), ("custom", "new-relay"),
    ("vllm", "vllm"), ("custom", "vllm"),
])
def test_disabled_named_provider_fails_before_opening_a_codex_thread(monkeypatch, provider, requested_provider):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import hermes_cli.runtime_provider as rp
    from agent.codex_runtime import run_codex_app_server_turn

    monkeypatch.setattr(rp, "load_config", lambda: {"providers": {
        requested_provider: {"api": "https://new.example/v1", "enabled": False},
    }})
    client = Mock()
    monkeypatch.setattr(session_mod, "CodexAppServerClient", client)
    agent = SimpleNamespace(provider=provider, requested_provider=requested_provider,
                            base_url="https://new.example/v1", _interrupt_requested=False)
    result = run_codex_app_server_turn(agent, user_message="hi", original_user_message="hi",
                                       messages=[], effective_task_id="t")
    assert not result["completed"] and result["api_calls"] == 0
    assert "not enabled or configured" in result["error"]
    client.assert_not_called()


def test_open_code_provider_accepts_canonical_codex_endpoint(monkeypatch):
    from types import SimpleNamespace

    import hermes_cli.runtime_provider as rp
    from agent.codex_runtime import _codex_model_provider

    monkeypatch.setattr(rp, "load_config", lambda: {"providers": {
        "named-zen": {"api": "https://opencode.ai/zen"},
        "opencode-go-bridge": {"api": "https://opencode.ai/zen/v1", "api_mode": "codex_responses"},
    }})
    agent = SimpleNamespace(provider="named-zen", base_url="https://opencode.ai/zen/v1")
    assert _codex_model_provider(agent) == "named-zen"
    agent.base_url = "https://opencode.ai/zen/go/v1"
    with pytest.raises(ValueError, match="does not match the active route endpoint"):
        _codex_model_provider(agent)
    agent.provider = "opencode-go-bridge"
    with pytest.raises(ValueError, match="does not match the active route endpoint"):
        _codex_model_provider(agent)


@pytest.mark.parametrize("provider", ["openrouter", "vllm"])
def test_non_named_route_keeps_codex_configured_default(monkeypatch, provider):
    from types import SimpleNamespace

    import hermes_cli.runtime_provider as rp
    from agent.codex_runtime import _codex_model_provider

    monkeypatch.setattr(rp, "load_config", lambda: {"providers": {}})
    agent = SimpleNamespace(provider=provider, requested_provider=provider, base_url="https://built-in.example/v1")
    assert _codex_model_provider(agent) is None


def test_the_binding_is_stored_and_read_through_the_writer_handle(tmp_path):
    """An agent with a writer's storage handle beside its store keeps the binding through the handle."""
    from types import SimpleNamespace

    import persistence_assembly
    from agent.codex_runtime import _store_codex_thread_id, _stored_codex_thread_id

    db = open_persistence(profile_scope(home=Path(tmp_path)))
    seed_session(db, SID, "cli")
    try:
        with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=tmp_path)) as handle:
            agent = SimpleNamespace(_session_db=db, session_id=SID, persistence=handle)
            _store_codex_thread_id(agent, "thread-9")
            assert db.sessions.get_model_config_value(SID, "codex_thread_id") == "thread-9"
            assert _stored_codex_thread_id(agent) == "thread-9"
            _store_codex_thread_id(agent, None)
            assert _stored_codex_thread_id(agent) is None
    finally:
        db.close()
