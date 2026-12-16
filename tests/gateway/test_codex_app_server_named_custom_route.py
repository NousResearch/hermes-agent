"""Regression tests for #161820: gateway default-route fast path and managed workers honour
``model.openai_runtime: codex_app_server`` for named custom providers and pass ``modelProvider``
from the frozen policy snapshot."""
from __future__ import annotations

import json
import secrets
from types import SimpleNamespace

import pytest

from tests.agent.transports.test_codex_app_server_session import FakeClient
from tests.gateway.test_managed_turn_contract import assignment

RELAY_URL = "https://relay.example.test/v1"
KEY_ENV = "ALPHA_TEST_KEY"


@pytest.fixture(autouse=True)
def _alpha_key_env(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "sk-frozen-secret")


def _frozen_named_custom_config(provider_name: str, *, openai_runtime: str | None = "codex_app_server",
                                transport: str | None = None) -> dict:
    model_cfg: dict = {
        "provider": provider_name,
        "default": "corp/gpt-5.4",
        "base_url": RELAY_URL,
    }
    if openai_runtime is not None:
        model_cfg["openai_runtime"] = openai_runtime
    entry: dict = {"api": RELAY_URL, "key_env": KEY_ENV}
    if transport is not None:
        entry["transport"] = transport
    return {"model": model_cfg, "providers": {"alpha": entry}}


def _policy_for(tmp_path, config: dict):
    from gateway.session_policy import build_policy
    params: dict = {"cwd": str(tmp_path), "toolsets": []}
    default_model = (config.get("model") or {}).get("default")
    if default_model:
        params["model"] = default_model
    return build_policy(params, config, profile_terminal=False)


@pytest.mark.parametrize("provider_name", ["alpha", "custom:alpha"])
@pytest.mark.parametrize("transport", [None, "codex_responses"])
def test_route_runtime_applies_codex_app_server_overlay_for_named_custom_providers(
    tmp_path, caplog, provider_name, transport
):
    """The named-custom fast path in route_runtime honours ``model.openai_runtime: codex_app_server``
    for both ``alpha`` and ``custom:alpha``, logs one INFO override, and pins ``codex_model_provider``."""
    from gateway.session_worker_construct import route_runtime

    config = _frozen_named_custom_config(provider_name, openai_runtime="codex_app_server", transport=transport)
    policy = _policy_for(tmp_path, config)
    frozen, model = policy.effective()

    with caplog.at_level("INFO", logger="hermes_cli.runtime_provider"):
        runtime, fallback = route_runtime(policy, frozen, model, None, fallback=False)

    assert fallback is None
    assert (runtime["provider"], runtime["requested_provider"], runtime["api_mode"]) == (
        "custom", provider_name, "codex_app_server",
    )
    assert runtime.get("codex_model_provider") == "alpha"
    override_logs = [r.getMessage() for r in caplog.records if "model.openai_runtime=codex_app_server overrides" in r.getMessage()]
    assert len(override_logs) == 1
    assert "[model_providers.alpha]" in override_logs[0]
    assert "own login" not in override_logs[0]


@pytest.mark.parametrize("provider_name", ["alpha", "custom:alpha"])
@pytest.mark.parametrize("openai_runtime", [None, "auto"])
def test_route_runtime_keeps_wire_api_mode_when_openai_runtime_unset_or_auto(
    tmp_path, caplog, provider_name, openai_runtime
):
    from gateway.session_worker_construct import route_runtime

    config = _frozen_named_custom_config(provider_name, openai_runtime=openai_runtime, transport="codex_responses")
    policy = _policy_for(tmp_path, config)
    frozen, model = policy.effective()

    with caplog.at_level("INFO", logger="hermes_cli.runtime_provider"):
        runtime, fallback = route_runtime(policy, frozen, model, None, fallback=False)

    assert fallback is None
    assert runtime["api_mode"] == "codex_responses"
    assert "codex_model_provider" not in runtime
    assert not [r for r in caplog.records if "model.openai_runtime=codex_app_server overrides" in r.getMessage()]


def test_route_runtime_keeps_named_custom_fast_path_for_anthropic_with_azure_url(tmp_path):
    """Keeping the fast path matters: with a bound launch URL + launch key, full
    ``resolve_runtime_provider`` picks ``azure-explicit`` while ``route_runtime`` stays on
    ``custom_provider:anthropic``."""
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    azure_url = "https://my-resource.openai.azure.com/openai/deployments/claude-test"
    config = {
        "model": {"provider": "anthropic", "default": "claude-test", "base_url": azure_url},
        "providers": {"anthropic": {"api": azure_url, "key_env": KEY_ENV}},
    }
    policy = build_policy(
        {"cwd": str(tmp_path), "toolsets": [], "model": "claude-test", "base_url": azure_url},
        config,
        profile_terminal=False,
    )
    frozen, model = policy.effective()

    with frozen_runtime_config(frozen):
        full_runtime = resolve_runtime_provider(
            requested="anthropic", target_model=model,
            explicit_base_url=azure_url, explicit_api_key="sk-launch",
        )
    assert full_runtime["source"] == "azure-explicit"

    runtime, fallback = route_runtime(policy, frozen, model, "sk-launch", fallback=False)

    assert fallback is None
    assert runtime["provider"] == "custom"
    assert runtime["source"] == "custom_provider:anthropic"


def test_route_runtime_pool_hit_keeps_requested_provider_and_codex_overlay(tmp_path, monkeypatch):
    """A pooled named custom provider on the fast path still carries requested_provider,
    codex_app_server api_mode, and the pinned codex_model_provider id."""
    from gateway.session_worker_construct import route_runtime
    from hermes_cli import runtime_provider as rp

    config = _frozen_named_custom_config("alpha", openai_runtime="codex_app_server")
    config["providers"]["alpha"].pop("key_env")
    policy = _policy_for(tmp_path, config)
    frozen, model = policy.effective()

    monkeypatch.setattr(
        rp,
        "_try_resolve_from_custom_pool",
        lambda base_url, provider_label, api_mode=None, provider_name=None: {
            "provider": provider_label,
            "api_mode": api_mode or "chat_completions",
            "base_url": base_url,
            "api_key": "sk-pooled",
            "source": "pool:custom:alpha",
        },
    )

    runtime, fallback = route_runtime(policy, frozen, model, None, fallback=False)

    assert fallback is None
    assert (runtime["provider"], runtime["requested_provider"], runtime["api_mode"]) == (
        "custom", "alpha", "codex_app_server",
    )
    assert runtime.get("codex_model_provider") == "alpha"


def _codex_worker_frame(tmp_path, monkeypatch, provider_name: str):
    """Bootstrap frame whose frozen policy defines ``providers.alpha`` with codex_app_server,
    while live HERMES_HOME/config.yaml has no ``providers.alpha`` entry at all."""
    home = tmp_path / "hermes-home"
    home.mkdir(parents=True, exist_ok=True)
    # Live config on disk deliberately omits providers.alpha to prove thread/start uses the frozen snapshot.
    (home / "config.yaml").write_text(json.dumps({
        "model": {"provider": "openrouter", "default": "openai/gpt-4.1"},
    }), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    frame, _ = assignment(tmp_path, monkeypatch)
    frozen_cfg = json.loads(frame["policy"]["config_json"])
    frozen_cfg.update(_frozen_named_custom_config(provider_name, openai_runtime="codex_app_server"))
    request = {k: v for k, v in json.loads(frame["policy"]["request_json"]).items() if k not in ("provider", "base_url")}
    policy = {
        **frame["policy"],
        "model": "corp/gpt-5.4",
        "config_json": json.dumps(frozen_cfg),
        "request_json": json.dumps(request),
    }
    return {**frame, "home": str(home), "scope": {**frame["scope"], "profile_id": str(home)},
            "policy": policy, "api_key": None}


@pytest.mark.parametrize("provider_name", ["alpha", "custom:alpha"])
def test_managed_worker_sends_model_provider_from_frozen_snapshot_on_thread_start(
    tmp_path, monkeypatch, provider_name
):
    """Real managed worker -> real AIAgent -> CodexAppServerSession -> FakeClient RPC:
    even when ``providers.alpha`` exists only in the frozen policy snapshot (removed from live
    config.yaml), ``thread/start`` sends ``modelProvider='alpha'`` and never leaks the API key."""
    from agent.transports import codex_app_server_session as sess_mod
    from run_agent import AIAgent

    clients: list[FakeClient] = []
    real_session_cls = sess_mod.CodexAppServerSession

    def build_session(**kw):
        client = FakeClient()
        client.queue_notification("turn/started", threadId="t", turn={"id": "tu1"})
        client.queue_notification(
            "item/completed",
            item={"type": "agentMessage", "id": "m1", "text": "hello from alpha"},
            threadId="t", turnId="tu1",
        )
        client.queue_notification(
            "turn/completed",
            threadId="t",
            turn={"id": "tu1", "status": "completed", "error": None},
        )
        clients.append(client)
        return real_session_cls(**{**kw, "client_factory": lambda **_: client})

    monkeypatch.setattr(sess_mod, "CodexAppServerSession", build_session)

    frame = _codex_worker_frame(tmp_path, monkeypatch, provider_name)
    sent: list[tuple[str, dict]] = []
    built: dict = {}

    class RealCodexAgent(AIAgent):
        def __init__(self, **kwargs):
            built.update(kwargs)
            super().__init__(**kwargs)

    # Fail fast on the main thread if the turn falls through into the generic HTTP loop instead of codex_app_server.
    monkeypatch.setattr(
        "agent.conversation_loop.begin_iteration",
        lambda *_a, **_k: pytest.fail(
            f"entered generic HTTP loop instead of codex_app_server (api_mode={built.get('api_mode')!r})"
        ),
    )

    # Run the real managed_worker.execute() path with the real AIAgent.run_conversation() (not stubbed).
    from agent import managed_worker as worker
    import threading

    class Store:
        def __init__(self, *args): pass
        def get_messages_as_conversation(self, sid): return []
        def get_session_model_config_value(self, sid, key): return None
        def patch_session_model_config(self, sid, patch): pass
        def create_session(self, *args, **kwargs): pass
        def append_messages_batch(self, *args, **kwargs): pass
        def flush_token_counts(self): pass
        def finish(self): pass
        def close(self): pass

    class Controls:
        def __init__(self, *args):
            self.stopped, self.finish = threading.Event(), threading.Event()
            self.finish.set()
        def approval(self, data): pass
        def clarify(self, questions): pass

    monkeypatch.setattr(worker, "bind_worker_policy", lambda _frame: None)
    monkeypatch.setattr(worker, "discover_profile_mcp", lambda _policy: None)
    monkeypatch.setattr(worker, "retire_agent", lambda agent: agent.release_clients())
    monkeypatch.setattr(worker, "WorkerControls", Controls)
    monkeypatch.setattr("agent.runtime_session_store.WorkerRPC", lambda home: lambda *a, **k: {"owner_epoch": 1})
    monkeypatch.setattr("agent.runtime_session_store.RuntimeSessionStore", Store)
    monkeypatch.setattr("terminal_backends.process_registry.process_registry.recover_from_checkpoint", lambda: None)
    monkeypatch.setattr("run_agent.AIAgent", RealCodexAgent)
    monkeypatch.setattr("agent.title_generator.wait_for_title_upgrades", lambda: None)

    worker.execute(frame, SimpleNamespace(send=lambda kind, **payload: sent.append((kind, payload))))

    assert built["api_mode"] == "codex_app_server"
    assert built["provider"] == "custom"
    assert built["requested_provider"] == provider_name
    assert clients, "CodexAppServerSession was not created"
    thread_start = next(p for (m, p) in clients[-1].requests if m == "thread/start")
    assert thread_start["modelProvider"] == "alpha"
    assert thread_start["model"] == "corp/gpt-5.4"
    assert "sk-frozen-secret" not in repr(clients[-1].requests)
    result_frames = [payload["result"] for kind, payload in sent if kind == "result"]
    assert result_frames and result_frames[-1]["final_response"] == "hello from alpha"


def test_in_process_policy_route_pins_model_provider_and_retires_thread_on_switch(tmp_path, monkeypatch):
    """In-process policy turn (``_resolve_policy_agent_runtime`` -> ``_resolve_turn_agent_config`` ->
    ``AIAgent`` -> ``_ensure_codex_session``): sends ``modelProvider='alpha'`` even after
    ``providers.alpha`` is gone from live config.yaml, and an in-place switch away from ``alpha``
    still clears the pin and retires the thread."""
    from agent.codex_runtime import _ensure_codex_session
    from agent.transports import codex_app_server_session as sess_mod
    from gateway.run_turn_prepare import GatewayTurnPrepareMixin, _resolve_policy_agent_runtime
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({
        "model": {"provider": "openrouter", "default": "openai/gpt-4.1"},
    }), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))

    config = _frozen_named_custom_config("alpha", openai_runtime="codex_app_server")
    policy = _policy_for(tmp_path, config)
    runner = SimpleNamespace(_service_tier=None)

    model, runtime_kwargs = _resolve_policy_agent_runtime(runner, policy, fallback=False)
    route = GatewayTurnPrepareMixin._resolve_turn_agent_config(runner, "hi", model, runtime_kwargs)

    clients: list[FakeClient] = []
    real_session_cls = sess_mod.CodexAppServerSession

    def build_session(**kw):
        clients.append(FakeClient())
        return real_session_cls(**{**kw, "client_factory": lambda **_: clients[-1]})

    monkeypatch.setattr(sess_mod, "CodexAppServerSession", build_session)

    agent = AIAgent(
        model=route["model"],
        **route["runtime"],
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        _ensure_codex_session(agent)
        agent._codex_session.ensure_started()
        first_start = next(p for (m, p) in clients[-1].requests if m == "thread/start")
        assert first_start["modelProvider"] == "alpha"
        assert first_start["model"] == "corp/gpt-5.4"

        # Simulate an in-place /model switch to codex's own provider: old session must retire and
        # the fresh thread must omit modelProvider and strip the openai/ prefix.
        first_client = clients[-1]
        agent.provider = "openai-codex"
        agent.requested_provider = "openai-codex"
        agent.model = "openai/gpt-5.5"
        _ensure_codex_session(agent)
        agent._codex_session.ensure_started()
        assert first_client._closed is True
        second_start = next(p for (m, p) in clients[-1].requests if m == "thread/start")
        assert "modelProvider" not in second_start
        assert second_start["model"] == "gpt-5.5"
    finally:
        agent.release_clients()


def test_worker_route_still_returns_empty_dict_on_fallback_entry(tmp_path, monkeypatch):
    """Preserves the fallback contract: when route_runtime lands on a fallback_entry,
    worker_route returns ``{}`` instead of leaking fallback provider/api_mode onto the primary."""
    from gateway.session_worker_construct import worker_route

    config = _frozen_named_custom_config("alpha", openai_runtime="codex_app_server")
    policy = _policy_for(tmp_path, config)
    monkeypatch.setattr(
        "gateway.session_worker_construct.route_runtime",
        lambda *a, **k: (
            {"provider": "custom", "requested_provider": "alpha", "api_mode": "codex_app_server",
             "codex_model_provider": "alpha", "api_key": "fake-" + secrets.token_hex(4), "base_url": RELAY_URL},
            {"provider": "openrouter", "model": "fallback-model"},
        ),
    )

    assert worker_route(policy, {"api_key": None}) == {}


def test_one_turn_runtime_switches_codex_model_provider_and_restores_alpha(tmp_path, monkeypatch):
    """LOCAL ``custom:alpha`` -> ``/model --once`` to ``custom:beta`` sends ``modelProvider='beta'``
    on ``thread/start``, re-selecting ``alpha`` keeps ``modelProvider='alpha'``, returning to the
    session route restores ``alpha``, and switching to ``openai-codex`` drops the custom pin."""
    from agent.codex_runtime import _ensure_codex_session
    from agent.transports import codex_app_server_session as sess_mod
    from gateway.run_turn_prepare import GatewayTurnPrepareMixin, _resolve_policy_agent_runtime
    from gateway.session_cli_turn import one_turn_runtime
    from hermes_cli import model_switch
    from run_agent import AIAgent

    beta_url = "https://beta.example.test/v1"
    home = tmp_path / "hermes-home"
    home.mkdir(parents=True, exist_ok=True)
    # Live config omits both alpha and beta so resolution must rely on the frozen session config.
    (home / "config.yaml").write_text(json.dumps({
        "model": {"provider": "openrouter", "default": "openai/gpt-4.1"},
    }), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", lambda *_a, **_k: {
        "accepted": True, "persist": True, "recognized": True, "message": ""})
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_info", lambda *_a, **_k: None)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_capabilities", lambda *_a, **_k: None)

    config = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "beta": {"api": beta_url, "key_env": KEY_ENV},
        },
    }
    policy = _policy_for(tmp_path, config)
    runner = SimpleNamespace(_service_tier=None)
    session_model, session_runtime = _resolve_policy_agent_runtime(runner, policy, fallback=False)
    frozen_cfg = policy.config()

    clients: list[FakeClient] = []
    real_session_cls = sess_mod.CodexAppServerSession

    def build_session(**kw):
        clients.append(FakeClient())
        return real_session_cls(**{**kw, "client_factory": lambda **_: clients[-1]})

    monkeypatch.setattr(sess_mod, "CodexAppServerSession", build_session)

    def thread_start_for(model_name: str, runtime_kwargs: dict) -> dict:
        route = GatewayTurnPrepareMixin._resolve_turn_agent_config(runner, "hi", model_name, runtime_kwargs)
        agent = AIAgent(
            model=route["model"],
            **route["runtime"],
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            skip_background_review=True,
            cwd=str(tmp_path),
        )
        try:
            _ensure_codex_session(agent)
            agent._codex_session.ensure_started()
            return next(p for (m, p) in clients[-1].requests if m == "thread/start")
        finally:
            agent.release_clients()

    # 1. Switch --once to custom:beta and bare beta -> modelProvider='beta'.
    for target_provider in ("custom:beta", "beta"):
        beta_model, beta_rt = one_turn_runtime(
            {"model": "beta/gpt-5.4", "provider": target_provider},
            session_model, session_runtime, frozen_cfg,
        )
        assert (beta_rt["provider"], beta_rt["api_mode"], beta_rt.get("codex_model_provider")) == (
            "custom", "codex_app_server", "beta",
        )
        start = thread_start_for(beta_model, beta_rt)
        assert start["modelProvider"] == "beta"
        assert start["model"] == "beta/gpt-5.4"

    # 2. Re-selecting custom:alpha / alpha via --once keeps modelProvider='alpha'.
    for target_provider in ("custom:alpha", "alpha"):
        same_model, same_rt = one_turn_runtime(
            {"model": "corp/gpt-5.4-mini", "provider": target_provider},
            session_model, session_runtime, frozen_cfg,
        )
        assert (same_rt["provider"], same_rt["api_mode"], same_rt.get("codex_model_provider")) == (
            "custom", "codex_app_server", "alpha",
        )
        start = thread_start_for(same_model, same_rt)
        assert start["modelProvider"] == "alpha"
        assert start["model"] == "corp/gpt-5.4-mini"

    # 3. Next normal turn back on the session's alpha route still sends modelProvider='alpha'.
    restored_start = thread_start_for(session_model, session_runtime)
    assert restored_start["modelProvider"] == "alpha"
    assert restored_start["model"] == "corp/gpt-5.4"

    # 4. Switching --once to openai-codex drops the stale custom pin and omits modelProvider.
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_codex_runtime_credentials",
        lambda: {"base_url": "https://chatgpt.com/backend-api/codex", "api_key": "tok",
                 "source": "hermes-auth-store", "last_refresh": 1},
    )
    codex_model, codex_rt = one_turn_runtime(
        {"model": "gpt-5.5", "provider": "openai-codex"},
        session_model, session_runtime, frozen_cfg,
    )
    assert "codex_model_provider" not in codex_rt
    assert codex_rt["api_mode"] == "codex_app_server"
    codex_start = thread_start_for(codex_model, codex_rt)
    assert "modelProvider" not in codex_start
    assert codex_start["model"] == "gpt-5.5"


def test_codex_model_provider_parameter_is_keyword_only_after_existing_tail():
    """Public positional parameters of AIAgent.__init__ and init_agent must not shift."""
    import inspect
    from agent.agent_init import init_agent
    from run_agent import AIAgent

    for fn in (AIAgent.__init__, init_agent):
        params = list(inspect.signature(fn).parameters.values())
        positional_names = [p.name for p in params if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
        assert positional_names[positional_names.index("requested_provider") + 1] == "capabilities"
        kw_only = {p.name for p in params if p.kind is inspect.Parameter.KEYWORD_ONLY}
        assert "codex_model_provider" in kw_only
        assert "codex_model_provider" not in positional_names
        assert "codex_native_route" not in {p.name for p in params}


def test_api_server_explicit_provider_override_replaces_requested_and_codex_provider(tmp_path, monkeypatch):
    """API server with default ``custom:alpha`` and per-request ``custom:beta`` must carry
    ``beta``'s requested_provider + codex_model_provider onto ``thread/start`` (never leaving
    ``alpha`` behind), and switching to ``openai-codex`` must drop ``codex_model_provider``."""
    from agent.codex_runtime import _ensure_codex_session
    from agent.transports import codex_app_server_session as sess_mod
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import _runtime_agent_kwargs
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    beta_url = "https://beta.example.test/v1"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "beta": {"api": beta_url, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = object.__new__(APIServerAdapter)
    adapter._model_routes = {}
    adapter._model_name = "hermes-agent"
    adapter._last_resolved_model = {}
    adapter._session_model_override_for = lambda _key: None

    clients: list[FakeClient] = []
    real_session_cls = sess_mod.CodexAppServerSession

    def build_session(**kw):
        clients.append(FakeClient())
        return real_session_cls(**{**kw, "client_factory": lambda **_: clients[-1]})

    monkeypatch.setattr(sess_mod, "CodexAppServerSession", build_session)

    # Start from the default custom:alpha runtime, then apply per-request custom:beta.
    runtime_kwargs = _runtime_agent_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    assert runtime_kwargs["codex_model_provider"] == "alpha"

    model, _, _, _ = adapter._select_agent_runtime(
        runtime_kwargs, "corp/gpt-5.4",
        requested_model="beta/gpt-5.4", requested_provider="custom:beta",
        route=None, session_model=None, confirmed_runtime_lock=False,
        gateway_session_key=None, session_id=None,
    )
    assert (runtime_kwargs["provider"], runtime_kwargs["requested_provider"], runtime_kwargs["base_url"]) == (
        "custom", "custom:beta", beta_url,
    )
    assert runtime_kwargs.get("codex_model_provider") == "beta"
    assert runtime_kwargs["api_mode"] == "codex_app_server"

    agent = AIAgent(
        model=model, **runtime_kwargs,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        _ensure_codex_session(agent)
        agent._codex_session.ensure_started()
        beta_start = next(p for (m, p) in clients[-1].requests if m == "thread/start")
        assert beta_start["modelProvider"] == "beta"
        assert beta_start["model"] == "beta/gpt-5.4"
    finally:
        agent.release_clients()

    # Switching an alpha runtime to openai-codex must clear codex_model_provider.
    monkeypatch.setattr(
        rp,
        "resolve_codex_runtime_credentials",
        lambda: {"base_url": "https://chatgpt.com/backend-api/codex", "api_key": "tok",
                 "source": "hermes-auth-store", "last_refresh": 1},
    )
    codex_rt = _runtime_agent_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    adapter._select_agent_runtime(
        codex_rt, "corp/gpt-5.4",
        requested_model="gpt-5.5", requested_provider="openai-codex",
        route=None, session_model=None, confirmed_runtime_lock=False,
        gateway_session_key=None, session_id=None,
    )
    assert "codex_model_provider" not in codex_rt
    assert codex_rt["provider"] == "openai-codex"
    assert codex_rt["requested_provider"] == "openai-codex"


def test_gateway_model_switch_cached_and_rehydrated_send_target_codex_model_provider(tmp_path, monkeypatch):
    """Ordinary gateway ``/model`` switch from ``custom:alpha`` to ``custom:beta`` preserves
    ``provider='custom'`` + ``codex_model_provider='beta'`` both on the in-place cached agent
    and after a restart rehydrating the persisted session override."""
    import asyncio
    from agent.codex_runtime import _ensure_codex_session
    from agent.transports import codex_app_server_session as sess_mod
    from gateway.config import Platform
    from gateway.run import GatewayRunner, _runtime_agent_kwargs
    from gateway.session import SessionSource
    from gateway.slash_commands_model import _ModelSwitchContext
    from hermes_cli import model_switch, runtime_provider as rp
    from run_agent import AIAgent

    beta_url = "https://beta.example.test/v1"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "beta": {"api": beta_url, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda *a, **k: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", lambda *_a, **_k: {
        "accepted": True, "persist": True, "recognized": True, "message": ""})
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_info", lambda *_a, **_k: None)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_capabilities", lambda *_a, **_k: None)

    from hermes_cli.config import get_compatible_custom_providers
    result = model_switch.switch_model(
        raw_input="beta/gpt-5.4",
        current_provider="custom:alpha",
        current_model="corp/gpt-5.4",
        current_base_url=RELAY_URL,
        current_api_key="sk-frozen-secret",
        is_global=False,
        explicit_provider="custom:beta",
        user_providers=cfg["providers"],
        custom_providers=get_compatible_custom_providers(cfg),
    )
    assert result.success
    assert (result.target_provider, result.runtime_provider, result.codex_model_provider, result.api_mode) == (
        "custom:beta", "custom", "beta", "codex_app_server",
    )

    clients: list[FakeClient] = []
    real_session_cls = sess_mod.CodexAppServerSession

    def build_session(**kw):
        clients.append(FakeClient())
        return real_session_cls(**{**kw, "client_factory": lambda **_: clients[-1]})

    monkeypatch.setattr(sess_mod, "CodexAppServerSession", build_session)

    # 1. In-place switch on a cached AIAgent retires alpha's thread and starts beta's with modelProvider='beta'.
    alpha_rt = _runtime_agent_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    cached_agent = AIAgent(
        model="corp/gpt-5.4", **alpha_rt,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._session_states = {}
    runner._pending_model_notes = {}
    runner._cached_agent_for = lambda _key: cached_agent
    persisted_overrides: dict[str, dict] = {}
    runner.session_store = SimpleNamespace(
        set_model_override=lambda key, ov: persisted_overrides.__setitem__(key, dict(ov)),
        get_model_override=lambda key: dict(persisted_overrides[key]) if key in persisted_overrides else None,
        clear_model_override=lambda key: persisted_overrides.pop(key, None),
    )
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm")
    ctx = _ModelSwitchContext(
        session_key="agent:main:telegram:dm:1",
        source=source,
        config_path=tmp_path / "config.yaml",
        current_model="corp/gpt-5.4",
        current_provider="custom:alpha",
        route_provider="custom:alpha",
        current_base_url=RELAY_URL,
        current_api_key="sk-frozen-secret",
        user_provs=cfg["providers"],
        custom_provs=[],
        persist_global=False,
        restore_snapshot=None,
    )
    try:
        _ensure_codex_session(cached_agent)
        cached_agent._codex_session.ensure_started()
        assert next(p for (m, p) in clients[-1].requests if m == "thread/start")["modelProvider"] == "alpha"
        alpha_client = clients[-1]

        err = runner._switch_cached_agent_model(result, ctx, picker=False)
        assert err is None
        _ensure_codex_session(cached_agent)
        cached_agent._codex_session.ensure_started()
        assert alpha_client._closed is True
        beta_start = next(p for (m, p) in clients[-1].requests if m == "thread/start")
        assert beta_start["modelProvider"] == "beta"
        assert beta_start["model"] == "beta/gpt-5.4"

        asyncio.run(runner._record_model_switch(result, ctx, source=source, one_turn=False, picker=False))
        # Persist the override the way _finish_switch does on the real gateway.
        runner.session_store.set_model_override(ctx.session_key, {
            "model": runner._session_model_overrides[ctx.session_key]["model"],
            "provider": runner._session_model_overrides[ctx.session_key]["provider"],
            "base_url": runner._session_model_overrides[ctx.session_key]["base_url"],
        })
    finally:
        cached_agent.release_clients()

    # 2. Simulated restart: rehydrate the persisted override, apply over alpha default, build AIAgent.
    restarted = GatewayRunner.__new__(GatewayRunner)
    restarted._session_states = {}
    restarted.session_store = runner.session_store
    restarted._rehydrate_session_model_override(ctx.session_key)
    rehydrated = restarted._session_model_override(ctx.session_key)
    assert rehydrated["provider"] == "custom:beta"
    assert rehydrated["runtime_provider"] == "custom"
    assert rehydrated["codex_model_provider"] == "beta"

    merged_model, merged_rt = restarted._apply_session_model_override(
        ctx.session_key, "corp/gpt-5.4", dict(alpha_rt),
    )
    assert (merged_model, merged_rt["provider"], merged_rt["requested_provider"], merged_rt["codex_model_provider"]) == (
        "beta/gpt-5.4", "custom", "custom:beta", "beta",
    )
    restarted_agent = AIAgent(
        model=merged_model, **merged_rt,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        _ensure_codex_session(restarted_agent)
        restarted_agent._codex_session.ensure_started()
        restarted_start = next(p for (m, p) in clients[-1].requests if m == "thread/start")
        assert restarted_start["modelProvider"] == "beta"
        assert restarted_start["model"] == "beta/gpt-5.4"
    finally:
        restarted_agent.release_clients()




@pytest.mark.parametrize("fb_provider", ["custom:beta", "beta"])
def test_pre_agent_fallback_from_openai_codex_to_named_custom_sends_model_provider(
    tmp_path, monkeypatch, fb_provider
):
    """Pre-agent fallback (``openai-codex`` without OAuth -> named custom ``beta``) preserves
    ``#98739``'s configured provider identity AND still sends ``modelProvider='beta'`` on
    ``thread/start`` even if live config later drops ``beta``."""
    from agent.codex_runtime import _ensure_codex_session
    from agent.transports import codex_app_server_session as sess_mod
    from gateway.run import _runtime_agent_kwargs
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import AuthError
    from run_agent import AIAgent

    beta_url = "https://beta.example.test/v1"
    cfg = {
        "model": {
            "provider": "openai-codex",
            "default": "gpt-5.5",
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "beta": {"api": beta_url, "key_env": KEY_ENV},
        },
        "fallback_providers": [{"provider": fb_provider, "model": "beta/model"}],
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)
    monkeypatch.setattr(
        rp,
        "resolve_codex_runtime_credentials",
        lambda: (_ for _ in ()).throw(AuthError("no codex oauth", provider="openai-codex")),
    )

    runtime, entry = rp.resolve_runtime_with_fallback(cfg, requested="openai-codex", target_model="gpt-5.5")
    assert entry == {"provider": fb_provider, "model": "beta/model"}
    assert runtime["provider"] == fb_provider
    assert runtime["api_mode"] == "codex_app_server"
    assert runtime["codex_model_provider"] == "beta"

    clients: list[FakeClient] = []
    real_session_cls = sess_mod.CodexAppServerSession

    def build_session(**kw):
        clients.append(FakeClient())
        return real_session_cls(**{**kw, "client_factory": lambda **_: clients[-1]})

    monkeypatch.setattr(sess_mod, "CodexAppServerSession", build_session)

    # Drop beta from live config before starting the session so the pin is exercised too.
    agent = AIAgent(
        model="beta/model",
        **_runtime_agent_kwargs(runtime),
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    monkeypatch.setattr(rp, "load_config", lambda: {"model": {"provider": "openrouter", "default": "openai/gpt-4.1"}})
    try:
        _ensure_codex_session(agent)
        agent._codex_session.ensure_started()
        start = next(p for (m, p) in clients[-1].requests if m == "thread/start")
        assert start["modelProvider"] == "beta"
        assert start["model"] == "beta/model"
    finally:
        agent.release_clients()


def test_auto_mode_preserves_named_custom_billing_provider_on_once_and_rehydrate(tmp_path, monkeypatch):
    """When ``openai_runtime`` is ``auto`` (non-codex), ``/model --once`` and post-restart
    rehydration must keep ``beta`` / ``custom:anthropic`` as ``provider`` instead of collapsing
    billing identity to bare ``custom``."""
    from gateway.run import GatewayRunner
    from gateway.run_turn_prepare import _resolve_policy_agent_runtime
    from gateway.session_cli_turn import one_turn_runtime
    from hermes_cli import model_switch, runtime_provider as rp

    beta_url = "https://beta.example.test/v1"
    azure_url = "https://my-resource.openai.azure.com/openai/deployments/claude-test"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "auto",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "beta": {"api": beta_url, "key_env": KEY_ENV},
            "anthropic": {"api": azure_url, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda *a, **k: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", lambda *_a, **_k: {
        "accepted": True, "persist": True, "recognized": True, "message": ""})
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_info", lambda *_a, **_k: None)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_capabilities", lambda *_a, **_k: None)

    policy = _policy_for(tmp_path, cfg)
    runner = SimpleNamespace(_service_tier=None)
    session_model, session_runtime = _resolve_policy_agent_runtime(runner, policy, fallback=False)
    frozen_cfg = policy.config()

    for target_provider, target_model, expected_provider in (
        ("beta", "beta/model", "beta"),
        ("anthropic", "claude-test", "custom:anthropic"),
    ):
        _m, rt = one_turn_runtime(
            {"model": target_model, "provider": target_provider},
            session_model, session_runtime, frozen_cfg,
        )
        assert rt["provider"] == expected_provider
        assert rt["api_mode"] != "codex_app_server"
        assert "codex_model_provider" not in rt

    for persisted_provider, persisted_model, persisted_url in (
        ("beta", "beta/model", beta_url),
        ("custom:anthropic", "claude-test", azure_url),
    ):
        gw = GatewayRunner.__new__(GatewayRunner)
        gw._session_states = {}
        gw.session_store = SimpleNamespace(
            get_model_override=lambda _key, p=persisted_provider, m=persisted_model, u=persisted_url: {
                "model": m, "provider": p, "base_url": u,
            },
        )
        skey = f"agent:main:telegram:dm:{persisted_provider}"
        gw._rehydrate_session_model_override(skey)
        ov = gw._session_model_override(skey)
        assert ov["provider"] == persisted_provider
        assert "runtime_provider" not in ov
        assert "codex_model_provider" not in ov
        _resolved_model, resolved_rt = gw._resolve_session_agent_runtime(session_key=skey, user_config=cfg)
        assert resolved_rt["provider"] == persisted_provider
        assert resolved_rt["api_mode"] != "codex_app_server"
        assert "codex_model_provider" not in resolved_rt


def test_switch_model_reloads_credential_pool_when_alias_changes_base_url_with_same_requested_provider(
    tmp_path, monkeypatch
):
    """Switching a cached agent to a direct alias with its own ``base_url`` and the same
    ``requested_provider`` must drop the old endpoint's credential pool and reload for the new URL,
    while a same-endpoint switch keeps the existing pool without churn."""
    from agent import custom_entry_pool
    from run_agent import AIAgent

    old_pool = SimpleNamespace(provider="custom:alpha", entries=list)
    alias_url = "https://alias.example.test/v1"
    reload_calls: list[tuple] = []

    def fake_load_route_pool(provider, base_url, requested_provider=None, **_kwargs):
        reload_calls.append((provider, base_url, requested_provider))

    monkeypatch.setattr(custom_entry_pool, "load_route_pool", fake_load_route_pool)

    agent = AIAgent(
        model="corp/gpt-5.4",
        provider="custom",
        requested_provider="custom:alpha",
        api_key="sk-frozen-secret",
        base_url=RELAY_URL,
        api_mode="chat_completions",
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        agent._credential_pool = old_pool
        # Same provider + same URL: keep existing pool, 0 reloads.
        agent.switch_model(
            new_model="corp/gpt-5.4-mini",
            new_provider="custom",
            api_key="sk-frozen-secret",
            base_url=RELAY_URL,
            api_mode="chat_completions",
            requested_provider="custom:alpha",
        )
        assert reload_calls == []
        assert agent._credential_pool is old_pool

        # Same requested_provider + DIFFERENT alias URL: reload once and drop old pool.
        agent.switch_model(
            new_model="alias/model",
            new_provider="custom:alpha",
            api_key="sk-alias-secret",
            base_url=alias_url,
            api_mode="chat_completions",
            requested_provider="custom:alpha",
        )
        assert len(reload_calls) == 1
        assert reload_calls[0][1] == alias_url
        assert agent._credential_pool is None
    finally:
        agent.release_clients()


def test_rehydrate_recovery_after_temporary_outage_sends_codex_model_provider(tmp_path, monkeypatch):
    """If ``custom:beta`` is unavailable during ``_rehydrate_session_model_override`` (leaving a
    credential-less override) and recovers on a later turn, ``_resolve_session_agent_runtime``
    must keep ``provider='custom'`` + ``codex_model_provider='beta'`` so ``thread/start`` sends
    ``modelProvider='beta'``."""
    from agent.codex_runtime import _ensure_codex_session
    from agent.transports import codex_app_server_session as sess_mod
    from gateway.run import GatewayRunner
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    beta_url = "https://beta.example.test/v1"
    beta_key_env = "BETA_RECOVERY_KEY"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "beta": {"api": beta_url, "key_env": beta_key_env},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    skey = "agent:main:telegram:dm:recovery"
    gw = GatewayRunner.__new__(GatewayRunner)
    gw._session_states = {}
    gw._serving_channel_config = lambda _source: None
    gw.session_store = SimpleNamespace(
        get_model_override=lambda _k: {"model": "beta/gpt-5.4", "provider": "custom:beta", "base_url": beta_url},
    )

    # Turn 1: beta is temporarily unavailable (disabled in config -> resolution fails).
    cfg["providers"]["beta"]["enabled"] = False
    gw._rehydrate_session_model_override(skey)
    incomplete = gw._session_model_override(skey)
    assert incomplete is not None and "api_key" not in incomplete

    model1, rt1 = gw._resolve_session_agent_runtime(session_key=skey, user_config=cfg)
    assert (model1, rt1["codex_model_provider"]) == ("corp/gpt-5.4", "alpha")
    from agent.primary_auth_fallback import take_pending_fallback
    assert take_pending_fallback()[0]

    # Turn 2: beta is re-enabled and its key is present -> recovers with codex_model_provider='beta'.
    cfg["providers"]["beta"]["enabled"] = True
    monkeypatch.setenv(beta_key_env, "sk-beta-recovered")
    model2, rt2 = gw._resolve_session_agent_runtime(session_key=skey, user_config=cfg)
    assert (model2, rt2["provider"], rt2["requested_provider"], rt2["api_mode"], rt2.get("codex_model_provider")) == (
        "beta/gpt-5.4", "custom", "custom:beta", "codex_app_server", "beta",
    )

    clients: list[FakeClient] = []
    real_session_cls = sess_mod.CodexAppServerSession

    def build_session(**kw):
        clients.append(FakeClient())
        return real_session_cls(**{**kw, "client_factory": lambda **_: clients[-1]})

    monkeypatch.setattr(sess_mod, "CodexAppServerSession", build_session)

    agent = AIAgent(
        model=model2, **rt2,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        _ensure_codex_session(agent)
        agent._codex_session.ensure_started()
        start = next(p for (m, p) in clients[-1].requests if m == "thread/start")
        assert start["modelProvider"] == "beta"
        assert start["model"] == "beta/gpt-5.4"
    finally:
        agent.release_clients()


def test_api_server_model_route_with_only_model_stays_on_named_custom_alpha_when_custom_base_url_set(
    tmp_path, monkeypatch
):
    """A ``model_routes`` alias specifying only ``model`` on a ``custom:alpha`` default must keep
    ``providers.alpha`` + ``codex_app_server`` instead of re-resolving bare ``custom`` against
    ``CUSTOM_BASE_URL`` in ``chat_completions``."""
    from agent.codex_runtime import _ensure_codex_session
    from agent.transports import codex_app_server_session as sess_mod
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import _runtime_agent_kwargs
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    monkeypatch.setenv("CUSTOM_BASE_URL", "https://unrelated-custom.example.test/v1")
    monkeypatch.setenv("CUSTOM_API_KEY", "sk-unrelated")
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = object.__new__(APIServerAdapter)
    adapter._model_routes = {"fast-alpha": {"model": "corp/gpt-5.4-fast"}}
    adapter._model_name = "hermes-agent"
    adapter._last_resolved_model = {}
    adapter._session_model_override_for = lambda _key: None

    runtime_kwargs = _runtime_agent_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    model, _, _, _ = adapter._select_agent_runtime(
        runtime_kwargs, "corp/gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "corp/gpt-5.4-fast"}, session_model=None,
        confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert model == "corp/gpt-5.4-fast"
    assert (runtime_kwargs["provider"], runtime_kwargs["requested_provider"], runtime_kwargs["base_url"]) == (
        "custom", "custom:alpha", RELAY_URL,
    )
    assert (runtime_kwargs["api_mode"], runtime_kwargs.get("codex_model_provider")) == (
        "codex_app_server", "alpha",
    )

    clients: list[FakeClient] = []
    real_session_cls = sess_mod.CodexAppServerSession

    def build_session(**kw):
        clients.append(FakeClient())
        return real_session_cls(**{**kw, "client_factory": lambda **_: clients[-1]})

    monkeypatch.setattr(sess_mod, "CodexAppServerSession", build_session)

    agent = AIAgent(
        model=model, **runtime_kwargs,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        _ensure_codex_session(agent)
        agent._codex_session.ensure_started()
        start = next(p for (m, p) in clients[-1].requests if m == "thread/start")
        assert start["modelProvider"] == "alpha"
        assert start["model"] == "corp/gpt-5.4-fast"
    finally:
        agent.release_clients()


@pytest.mark.parametrize("explicit_provider", ["opencode-go-bridge", "custom:opencode-go-bridge"])
def test_switch_model_keeps_codex_app_server_for_opencode_go_prefixed_custom_provider(
    monkeypatch, explicit_provider
):
    """``providers.opencode-go-bridge`` must stay on ``codex_app_server`` for both bare and
    ``custom:`` spellings instead of letting ``model_derived_api_mode`` rewrite only the bare form
    to ``chat_completions``."""
    from hermes_cli import model_switch, runtime_provider as rp
    from hermes_cli.config import get_compatible_custom_providers

    bridge_url = "https://bridge.example.test/v1"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "opencode-go-bridge": {"api": bridge_url, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda *a, **k: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", lambda *_a, **_k: {
        "accepted": True, "persist": True, "recognized": True, "message": ""})
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_info", lambda *_a, **_k: None)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_capabilities", lambda *_a, **_k: None)

    result = model_switch.switch_model(
        raw_input="bridge/gpt-5.4",
        current_provider="custom:alpha",
        current_model="corp/gpt-5.4",
        current_base_url=RELAY_URL,
        current_api_key="sk-frozen-secret",
        is_global=False,
        explicit_provider=explicit_provider,
        user_providers=cfg["providers"],
        custom_providers=get_compatible_custom_providers(cfg),
    )
    assert result.success
    assert (result.api_mode, result.runtime_provider, result.codex_model_provider, result.base_url) == (
        "codex_app_server", "custom", "opencode-go-bridge", bridge_url,
    )


def test_route_runtime_keeps_http_for_direct_alias_launch_url_even_when_named_entry_exists(tmp_path):
    """When ``ollama`` resolves via ``source='direct-alias'`` for an explicit launch URL B while
    ``providers.ollama`` points at A, ``route_runtime`` must keep HTTP/B instead of hijacking it
    into ``codex_app_server`` with ``codex_model_provider='ollama'``."""
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime

    entry_url = "https://ollama-a.example.test/v1"
    launch_url = "https://ollama-b.example.test/v1"
    cfg_launch = {
        "model": {
            "provider": "ollama",
            "default": "qwen3:32b",
            "base_url": launch_url,
            "openai_runtime": "codex_app_server",
        },
        "providers": {"ollama": {"api": entry_url, "key_env": KEY_ENV}},
    }
    policy_b = build_policy(
        {"cwd": str(tmp_path), "toolsets": [], "model": "qwen3:32b", "base_url": launch_url},
        cfg_launch,
        profile_terminal=False,
    )
    frozen_b, model_b = policy_b.effective()
    rt_b, fb_b = route_runtime(policy_b, frozen_b, model_b, "sk-launch-b", fallback=False)
    assert fb_b is None
    assert (rt_b["source"], rt_b["base_url"], rt_b["api_mode"]) == ("direct-alias", launch_url, "chat_completions")
    assert "codex_model_provider" not in rt_b

    # Control: without a launch URL override, providers.ollama resolves through custom_provider:ollama
    # and takes codex_app_server with codex_model_provider='ollama'.
    cfg_entry = {
        "model": {
            "provider": "ollama",
            "default": "qwen3:32b",
            "base_url": entry_url,
            "openai_runtime": "codex_app_server",
        },
        "providers": {"ollama": {"api": entry_url, "key_env": KEY_ENV}},
    }
    policy_a = _policy_for(tmp_path, cfg_entry)
    frozen_a, model_a = policy_a.effective()
    rt_a, fb_a = route_runtime(policy_a, frozen_a, model_a, None, fallback=False)
    assert fb_a is None
    assert (rt_a["source"], rt_a["api_mode"], rt_a.get("codex_model_provider")) == (
        "custom_provider:ollama", "codex_app_server", "ollama",
    )


def test_switch_model_prunes_actual_old_provider_when_auto_resolved_to_openrouter(tmp_path):
    """Switching from ``auto`` (resolved to ``openrouter``) to ``custom:beta`` must prune both
    ``openrouter`` and ``custom:beta`` from ``_fallback_chain``, leaving only ``groq``."""
    from run_agent import AIAgent

    agent = AIAgent(
        model="openai/gpt-4.1",
        provider="openrouter",
        requested_provider="auto",
        api_key="sk-or-secret",
        base_url="https://openrouter.ai/api/v1",
        api_mode="chat_completions",
        fallback_model=[
            {"provider": "openrouter", "model": "openai/gpt-4.1-mini"},
            {"provider": "custom:beta", "model": "beta/model"},
            {"provider": "groq", "model": "llama-3.3-70b"},
        ],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        agent.switch_model(
            new_model="beta/model",
            new_provider="custom:beta",
            api_key="sk-beta-secret",
            base_url="https://beta.example.test/v1",
            api_mode="chat_completions",
            requested_provider="custom:beta",
        )
        assert [entry["provider"] for entry in agent._fallback_chain] == ["groq"]
    finally:
        agent.release_clients()


def test_pre_agent_fallback_to_custom_providers_openai_codex_keeps_pin_while_builtin_stays_none(
    tmp_path, monkeypatch
):
    """Pre-agent fallback onto a user-defined ``providers.openai-codex`` entry keeps its explicit
    resolver pin (sending ``modelProvider='openai-codex'`` on ``thread/start``), while a built-in
    unpinned ``openai-codex`` agent still omits ``modelProvider`` even when that config block exists."""
    from agent.codex_runtime import _ensure_codex_session
    from agent.transports import codex_app_server_session as sess_mod
    from gateway.run import _runtime_agent_kwargs
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    empty_home = tmp_path / "empty-home"
    empty_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(empty_home))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_TOKEN", raising=False)
    proxy_url = "https://codex-proxy.example.test/v1"
    cfg = {
        "model": {
            "provider": "anthropic",
            "default": "claude-sonnet-4",
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "openai-codex": {"api": proxy_url, "key_env": KEY_ENV},
        },
        "fallback_providers": [{"provider": "openai-codex", "model": "proxy/gpt-5.4"}],
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    runtime, entry = rp.resolve_runtime_with_fallback(cfg, requested="anthropic", target_model="claude-sonnet-4")
    assert entry == {"provider": "openai-codex", "model": "proxy/gpt-5.4"}
    assert (runtime["provider"], runtime["api_mode"], runtime.get("codex_model_provider")) == (
        "openai-codex", "codex_app_server", "openai-codex",
    )

    clients: list[FakeClient] = []
    real_session_cls = sess_mod.CodexAppServerSession

    def build_session(**kw):
        clients.append(FakeClient())
        return real_session_cls(**{**kw, "client_factory": lambda **_: clients[-1]})

    monkeypatch.setattr(sess_mod, "CodexAppServerSession", build_session)

    custom_agent = AIAgent(
        model="proxy/gpt-5.4",
        **_runtime_agent_kwargs(runtime),
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        _ensure_codex_session(custom_agent)
        custom_agent._codex_session.ensure_started()
        custom_start = next(p for (m, p) in clients[-1].requests if m == "thread/start")
        assert custom_start["modelProvider"] == "openai-codex"
        assert custom_start["model"] == "proxy/gpt-5.4"
    finally:
        custom_agent.release_clients()

    # Built-in unpinned openai-codex must STILL omit modelProvider even while providers.openai-codex exists.
    builtin_agent = AIAgent(
        model="gpt-5.5",
        provider="openai-codex",
        requested_provider="openai-codex",
        api_key="tok",
        base_url="https://chatgpt.com/backend-api/codex",
        api_mode="codex_app_server",
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        _ensure_codex_session(builtin_agent)
        builtin_agent._codex_session.ensure_started()
        builtin_start = next(p for (m, p) in clients[-1].requests if m == "thread/start")
        assert "modelProvider" not in builtin_start
        assert builtin_start["model"] == "gpt-5.5"
    finally:
        builtin_agent.release_clients()


@pytest.mark.parametrize("provider_name", ["alpha", "custom:alpha"])
def test_route_runtime_and_resolver_drop_codex_when_launch_url_differs_from_named_entry(
    tmp_path, provider_name
):
    """When ``providers.alpha.api = A`` and an explicit launch URL ``B != A`` is supplied, both
    ``route_runtime`` and ``resolve_runtime_provider`` stay on HTTP/B without ``codex_app_server``;
    conversely, ``providers.ollama.api = A`` with explicit ``A`` keeps ``codex_app_server``."""
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    launch_url = "https://launch-b.example.test/v1"
    cfg_b = {
        "model": {
            "provider": provider_name,
            "default": "corp/gpt-5.4",
            "base_url": launch_url,
            "openai_runtime": "codex_app_server",
        },
        "providers": {"alpha": {"api": RELAY_URL, "key_env": KEY_ENV}},
    }
    policy_b = build_policy(
        {"cwd": str(tmp_path), "toolsets": [], "model": "corp/gpt-5.4", "base_url": launch_url},
        cfg_b,
        profile_terminal=False,
    )
    frozen_b, model_b = policy_b.effective()
    rt_b, fb_b = route_runtime(policy_b, frozen_b, model_b, "sk-launch-b", fallback=False)
    assert fb_b is None
    assert (rt_b["base_url"], rt_b["api_mode"]) == (launch_url, "chat_completions")
    assert "codex_model_provider" not in rt_b

    with frozen_runtime_config(frozen_b):
        full_b = resolve_runtime_provider(
            requested=provider_name, target_model=model_b,
            explicit_base_url=launch_url, explicit_api_key="sk-launch-b",
        )
    assert (full_b["base_url"], full_b["api_mode"]) == (launch_url, "chat_completions")
    assert "codex_model_provider" not in full_b

    # Converse: providers.ollama.api = A with explicit A (direct-alias matching entry URL) keeps Codex.
    ollama_url = "https://ollama-a.example.test/v1"
    cfg_ollama = {
        "model": {
            "provider": "ollama",
            "default": "qwen3:32b",
            "base_url": ollama_url,
            "openai_runtime": "codex_app_server",
        },
        "providers": {"ollama": {"api": ollama_url, "key_env": KEY_ENV}},
    }
    with frozen_runtime_config(cfg_ollama):
        full_ollama = resolve_runtime_provider(
            requested="ollama", target_model="qwen3:32b",
            explicit_base_url=ollama_url, explicit_api_key="sk-ollama",
        )
    assert (full_ollama["base_url"], full_ollama["api_mode"], full_ollama.get("codex_model_provider")) == (
        ollama_url, "codex_app_server", "ollama",
    )


def test_switch_model_compat_updating_same_custom_transport_without_base_url_or_requested_provider(tmp_path):
    """Legacy callers updating a ``provider='custom'`` / ``requested_provider='custom:alpha'``
    agent with ``new_provider=agent.provider`` and a refreshed key (no ``base_url`` or
    ``requested_provider``) must keep the endpoint, ``requested_provider``, and codex pin."""
    from agent.codex_runtime import _codex_model_provider
    from run_agent import AIAgent

    agent = AIAgent(
        model="corp/gpt-5.4",
        provider="custom",
        requested_provider="custom:alpha",
        api_key="sk-old",
        base_url=RELAY_URL,
        api_mode="codex_app_server",
        codex_model_provider="alpha",
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        agent.switch_model(
            new_model="corp/gpt-5.4-v2",
            new_provider=agent.provider,
            api_key="sk-refreshed",
            api_mode="codex_app_server",
        )
        assert (agent.model, agent.api_key, agent.base_url, agent.requested_provider) == (
            "corp/gpt-5.4-v2", "sk-refreshed", RELAY_URL, "custom:alpha",
        )
        assert _codex_model_provider(agent) == "alpha"

        agent.switch_model(
            new_model="corp/gpt-5.4-v3",
            new_provider=agent.provider,
            api_key="sk-refreshed-2",
        )
        assert (agent.model, agent.api_key, agent.base_url, agent.requested_provider) == (
            "corp/gpt-5.4-v3", "sk-refreshed-2", RELAY_URL, "custom:alpha",
        )
    finally:
        agent.release_clients()


@pytest.mark.parametrize("provider_name", ["openai", "openai-codex"])
def test_providers_openai_and_openai_codex_with_explicit_launch_url_b_stay_http(tmp_path, provider_name):
    """User-defined ``providers.openai`` / ``providers.openai-codex`` on A launched with bare name
    and explicit URL B != A must stay HTTP/B instead of matching the built-in Codex shortcut or
    sending ``modelProvider`` for A."""
    from agent.codex_runtime import _codex_model_provider
    from gateway.run import _runtime_agent_kwargs
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider
    from run_agent import AIAgent

    entry_url = "https://entry-a.example.test/v1"
    launch_url = "https://launch-b.example.test/v1"
    cfg_b = {
        "model": {
            "provider": provider_name,
            "default": "corp/gpt-5.4",
            "base_url": launch_url,
            "openai_runtime": "codex_app_server",
        },
        "providers": {provider_name: {"api": entry_url, "key_env": KEY_ENV}},
    }
    policy_b = build_policy(
        {"cwd": str(tmp_path), "toolsets": [], "model": "corp/gpt-5.4", "base_url": launch_url},
        cfg_b,
        profile_terminal=False,
    )
    frozen_b, model_b = policy_b.effective()
    rt_b, fb_b = route_runtime(policy_b, frozen_b, model_b, "sk-launch-b", fallback=False)
    assert fb_b is None
    assert (rt_b["base_url"], rt_b["api_mode"]) == (launch_url, "chat_completions")
    assert "codex_model_provider" not in rt_b

    with frozen_runtime_config(frozen_b):
        full_b = resolve_runtime_provider(
            requested=provider_name, target_model=model_b,
            explicit_base_url=launch_url, explicit_api_key="sk-launch-b",
        )
        assert (full_b["base_url"], full_b["api_mode"]) == (launch_url, "chat_completions")
        assert "codex_model_provider" not in full_b
        agent = AIAgent(
            model=model_b, **_runtime_agent_kwargs(rt_b),
            quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
            cwd=str(tmp_path),
        )
        try:
            assert (agent.api_mode, agent.base_url) == ("chat_completions", launch_url)
            assert _codex_model_provider(agent) is None
        finally:
            agent.release_clients()

    # Control: same entry WITHOUT launch override B keeps codex_app_server and codex_model_provider.
    cfg_a = {
        "model": {
            "provider": provider_name,
            "default": "corp/gpt-5.4",
            "base_url": entry_url,
            "openai_runtime": "codex_app_server",
        },
        "providers": {provider_name: {"api": entry_url, "key_env": KEY_ENV}},
    }
    policy_a = _policy_for(tmp_path, cfg_a)
    frozen_a, model_a = policy_a.effective()
    rt_a, fb_a = route_runtime(policy_a, frozen_a, model_a, None, fallback=False)
    assert fb_a is None
    assert (rt_a["api_mode"], rt_a.get("codex_model_provider")) == ("codex_app_server", provider_name)


def test_opencode_bridge_url_matching_keeps_codex_on_official_normalization_and_rejects_different_proxy_path(
    tmp_path,
):
    """Official ``https://opencode.ai/zen`` whose HTTP normalizer appends ``/v1`` stays on
    ``codex_app_server`` with no override; a third-party proxy ``/tenant/v1`` launched with
    explicit ``/tenant`` stays HTTP for both chat and anthropic models."""
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    official_cfg = {
        "model": {
            "provider": "opencode-zen-bridge",
            "default": "gpt-5.4",
            "base_url": "https://opencode.ai/zen",
            "openai_runtime": "codex_app_server",
        },
        "providers": {"opencode-zen-bridge": {"api": "https://opencode.ai/zen", "key_env": KEY_ENV}},
    }
    policy_zen = _policy_for(tmp_path, official_cfg)
    frozen_zen, model_zen = policy_zen.effective()
    rt_zen, fb_zen = route_runtime(policy_zen, frozen_zen, model_zen, None, fallback=False)
    assert fb_zen is None
    assert (rt_zen["api_mode"], rt_zen.get("codex_model_provider")) == ("codex_app_server", "opencode-zen-bridge")

    with frozen_runtime_config(official_cfg):
        full_zen = resolve_runtime_provider(requested="opencode-zen-bridge", target_model="gpt-5.4")
    assert (full_zen["api_mode"], full_zen.get("codex_model_provider")) == ("codex_app_server", "opencode-zen-bridge")

    proxy_entry = "https://proxy.example.test/tenant/v1"
    proxy_launch = "https://proxy.example.test/tenant"
    for target_model in ("gpt-5.4", "claude-sonnet-4"):
        proxy_cfg = {
            "model": {
                "provider": "opencode-go-bridge",
                "default": target_model,
                "base_url": proxy_launch,
                "openai_runtime": "codex_app_server",
            },
            "providers": {"opencode-go-bridge": {"api": proxy_entry, "key_env": KEY_ENV}},
        }
        policy_proxy = build_policy(
            {"cwd": str(tmp_path), "toolsets": [], "model": target_model, "base_url": proxy_launch},
            proxy_cfg,
            profile_terminal=False,
        )
        frozen_proxy, model_proxy = policy_proxy.effective()
        rt_proxy, fb_proxy = route_runtime(policy_proxy, frozen_proxy, model_proxy, "sk-proxy", fallback=False)
        assert fb_proxy is None
        assert rt_proxy["api_mode"] != "codex_app_server"
        assert "codex_model_provider" not in rt_proxy
        with frozen_runtime_config(proxy_cfg):
            full_proxy = resolve_runtime_provider(
                requested="opencode-go-bridge", target_model=target_model,
                explicit_base_url=proxy_launch, explicit_api_key="sk-proxy",
            )
        assert full_proxy["api_mode"] != "codex_app_server"
        assert "codex_model_provider" not in full_proxy


@pytest.mark.parametrize("provider_name", ["opencode-go-bridge", "custom:opencode-go-bridge"])
def test_route_runtime_private_opencode_go_bridge_claude_matches_both_bare_and_custom_prefixed(
    tmp_path, provider_name
):
    """Private ``providers.opencode-go-bridge`` on ``/tenant/v1`` with Claude (no launch URL)
    must take ``codex_app_server`` and pin ``codex_model_provider='opencode-go-bridge'`` for both
    bare ``opencode-go-bridge`` and ``custom:opencode-go-bridge``."""
    from gateway.session_worker_construct import route_runtime
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    proxy_v1 = "https://proxy.example.test/tenant/v1"
    cfg = {
        "model": {
            "provider": provider_name,
            "default": "claude-sonnet-4",
            "base_url": proxy_v1,
            "openai_runtime": "codex_app_server",
        },
        "providers": {"opencode-go-bridge": {"api": proxy_v1, "key_env": KEY_ENV}},
    }
    policy = _policy_for(tmp_path, cfg)
    frozen, model = policy.effective()
    rt, fb = route_runtime(policy, frozen, model, None, fallback=False)
    assert fb is None
    assert (rt["api_mode"], rt.get("codex_model_provider")) == ("codex_app_server", "opencode-go-bridge")

    with frozen_runtime_config(cfg):
        full = resolve_runtime_provider(requested=provider_name, target_model="claude-sonnet-4")
    assert (full["api_mode"], full.get("codex_model_provider")) == ("codex_app_server", "opencode-go-bridge")


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_api_server_explicit_route_key_survives_first_run_conversation_refresh(tmp_path, monkeypatch, openai_runtime):
    """(P2 #1) Alpha -> beta (chat_completions + key_env) via URL alias with explicit api_key
    must keep the alias key on the real SDK through run_conversation()'s turn-start env refresh;
    a keyless URL alias to beta must still pick up key_env rotations."""
    from types import SimpleNamespace
    from openai.resources.chat.completions import Completions
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv("BETA_R18_KEY", "sk-beta-env")
    url_a = "https://alpha-r18.example.test/v1"
    url_b = "https://beta-r18.example.test/v1"
    cfg = {
        "model": {"provider": "custom:alpha", "default": "corp/gpt-5.4", "base_url": url_a, "openai_runtime": openai_runtime},
        "providers": {
            "alpha": {"api": url_a, "key_env": KEY_ENV},
            "beta": {"api": url_b, "transport": "chat_completions", "key_env": "BETA_R18_KEY"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    agent = adapter._create_agent(route={"base_url": url_b, "api_key": "sk-alias-r18"})
    agent.skip_background_review = True
    observed_keys: list[tuple[str, str, str]] = []
    try:
        assert (agent.api_key, agent.client.api_key, agent.requested_provider) == (
            "sk-alias-r18", "sk-alias-r18", "custom:beta",
        )
        fake_resp = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="ok", tool_calls=None, reasoning_content=None),
                finish_reason="stop",
            )],
            usage=None,
        )

        def _fake_create(completions_self, **_kwargs):
            client = completions_self._client
            observed_keys.append((agent.api_key, client.api_key, str(client.base_url).rstrip("/")))
            return fake_resp

        monkeypatch.setattr(Completions, "create", _fake_create)
        agent.run_conversation("ping", persist_user_message="")
        assert observed_keys and set(observed_keys) == {("sk-alias-r18", "sk-alias-r18", url_b)}
        assert (agent.api_key, agent.client.api_key) == ("sk-alias-r18", "sk-alias-r18")
    finally:
        agent.release_clients()

    agent_keyless = adapter._create_agent(route={"base_url": url_b})
    try:
        assert (agent_keyless.api_key, agent_keyless.client.api_key, agent_keyless.requested_provider) == (
            "sk-beta-env", "sk-beta-env", "custom:beta",
        )
        assert agent_keyless._try_refresh_env_client_credentials() is False
        monkeypatch.setenv("BETA_R18_KEY", "sk-beta-rotated")
        assert agent_keyless._try_refresh_env_client_credentials() is True
        assert (agent_keyless.api_key, agent_keyless.client.api_key) == ("sk-beta-rotated", "sk-beta-rotated")
    finally:
        agent_keyless.release_clients()


def test_api_server_frozen_codex_alpha_moved_to_b_keeps_named_identity_for_key_env_refresh(tmp_path, monkeypatch):
    """(P2 #2) Frozen Codex custom:alpha on A, live providers.alpha moved to B with key_env:
    a URL-only alias targeting B without api_key leaves Codex onto B and must keep
    requested_provider='custom:alpha' (bound_named=True) so env key rotation still refreshes."""
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import _runtime_agent_kwargs
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("ALPHA_R18_KEY", "sk-alpha-v1")
    url_a = "https://alpha-old.example.test/v1"
    url_b = "https://alpha-moved.example.test/v1"
    cfg = {
        "model": {"provider": "custom:alpha", "default": "corp/gpt-5.4", "base_url": url_a, "openai_runtime": "codex_app_server"},
        "providers": {"alpha": {"api": url_a, "key_env": "ALPHA_R18_KEY"}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    saved_rt = _runtime_agent_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"), include_route_metadata=True)
    assert saved_rt["api_mode"] == "codex_app_server"

    cfg["providers"]["alpha"]["api"] = url_b
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = object.__new__(APIServerAdapter)
    adapter._model_routes = {}
    adapter._model_name = "hermes-agent"
    adapter._last_resolved_model = {}
    adapter._session_model_override_for = lambda _k: None

    rt = dict(saved_rt)
    model, _, _, _ = adapter._select_agent_runtime(
        rt, "corp/gpt-5.4",
        requested_model=None, requested_provider=None, route={"base_url": url_b},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt["provider"], rt["requested_provider"], rt["api_mode"], rt["base_url"], rt["api_key"]) == (
        "custom", "custom:alpha", "chat_completions", url_b, "sk-alpha-v1",
    )

    agent = AIAgent(
        model=model, **rt,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert (agent.requested_provider, agent.api_key, agent.client.api_key) == (
            "custom:alpha", "sk-alpha-v1", "sk-alpha-v1",
        )
        assert agent._try_refresh_env_client_credentials() is False
        monkeypatch.setenv("ALPHA_R18_KEY", "sk-alpha-v2")
        assert agent._try_refresh_env_client_credentials() is True
        assert (agent.api_key, agent.client.api_key) == ("sk-alpha-v2", "sk-alpha-v2")
    finally:
        agent.release_clients()


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_api_session_turn_prepare_and_cache_signature_preserve_explicit_route_api_key(tmp_path, monkeypatch, openai_runtime):
    """Main session API path: prepare_api_runtime -> _resolve_turn_agent_config ->
    _agent_config_signature -> AIAgent -> run_conversation() must carry explicit_route_api_key
    all the way into the SDK and distinguish explicit vs profile key in the cache signature even
    when both have the identical string value."""
    from types import SimpleNamespace
    from openai.resources.chat.completions import Completions
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import GatewayRunner, _runtime_agent_kwargs
    from gateway.session_api_turn import api_execution
    from gateway.session_api_turn import prepare_api_runtime
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("BETA_R19_KEY", "sk-beta-env")
    url_a = "https://alpha-r19.example.test/v1"
    url_b = "https://beta-r19.example.test/v1"
    cfg = {
        "model": {"provider": "custom:alpha", "default": "corp/gpt-5.4", "base_url": url_a, "openai_runtime": openai_runtime},
        "providers": {
            "alpha": {"api": url_a, "key_env": KEY_ENV},
            "beta": {"api": url_b, "transport": "chat_completions", "key_env": "BETA_R19_KEY"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    runner = SimpleNamespace(_service_tier=None)

    def _project_turn(route: dict) -> dict:
        rt = _runtime_agent_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"), include_route_metadata=True)
        tok = api_execution.set({"adapter": adapter, "settings": {"route": route}})
        try:
            model, rt = prepare_api_runtime("corp/gpt-5.4", rt)
        finally:
            api_execution.reset(tok)
        return GatewayRunner._resolve_turn_agent_config(runner, "ping", model, rt)

    turn_explicit = _project_turn({"base_url": url_b, "api_key": "sk-alias-r19"})
    assert turn_explicit["runtime"].get("explicit_route_api_key") is True

    turn_same_val_explicit = _project_turn({"base_url": url_b, "api_key": "sk-beta-env"})
    turn_same_val_profile = _project_turn({"base_url": url_b})
    assert turn_same_val_explicit["runtime"]["api_key"] == turn_same_val_profile["runtime"]["api_key"] == "sk-beta-env"
    sig_explicit = GatewayRunner._agent_config_signature("corp/gpt-5.4", turn_same_val_explicit["runtime"], [], "")
    sig_profile = GatewayRunner._agent_config_signature("corp/gpt-5.4", turn_same_val_profile["runtime"], [], "")
    assert sig_explicit != sig_profile
    assert turn_same_val_explicit["signature"] != turn_same_val_profile["signature"]

    agent = AIAgent(
        model=turn_explicit["model"], **turn_explicit["runtime"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    observed: list[tuple[str, str, str]] = []
    try:
        fake_resp = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="ok", tool_calls=None, reasoning_content=None),
                finish_reason="stop",
            )],
            usage=None,
        )

        def _fake_create(completions_self, **_kwargs):
            client = completions_self._client
            observed.append((agent.api_key, client.api_key, str(client.base_url).rstrip("/")))
            return fake_resp

        monkeypatch.setattr(Completions, "create", _fake_create)
        agent.run_conversation("ping", persist_user_message="")
        assert observed and set(observed) == {("sk-alias-r19", "sk-alias-r19", url_b)}
        assert (agent.api_key, agent.client.api_key) == ("sk-alias-r19", "sk-alias-r19")
    finally:
        agent.release_clients()


def test_explicit_route_api_key_survives_fallback_restore_even_with_beta_pool(tmp_path, monkeypatch):
    """After a fallback turn, restore_primary_runtime() on an agent with explicit_route_api_key=True
    must keep the explicit alias key and never rebind/swap a credential-pool row or env key over it."""
    from agent.credential_pool import CredentialPool, PooledCredential
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("BETA_R19_POOL_KEY", "sk-beta-env")
    url_b = "https://beta-r19-pool.example.test/v1"
    cfg = {
        "model": {"provider": "custom:beta", "default": "corp/gpt-5.4", "base_url": url_b, "openai_runtime": "auto"},
        "providers": {"beta": {"api": url_b, "transport": "chat_completions", "key_env": "BETA_R19_POOL_KEY"}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("beta", [
        PooledCredential(
            provider="beta", id="p0", label="pool-0", source="manual",
            auth_type="api_key", access_token="sk-pool-0", priority=0, base_url=url_b,
        ).to_dict(),
    ])

    agent = AIAgent(
        model="corp/gpt-5.4", provider="custom", requested_provider="custom:beta",
        base_url=url_b, api_mode="chat_completions", api_key="sk-alias-r19",
        explicit_route_api_key=True,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        # Simulate an active fallback holding another provider's pool and credential.
        agent._fallback_activated = True
        agent.provider = "openrouter"
        agent.api_key = "sk-fallback"
        agent._credential_pool = CredentialPool("openrouter", [])
        assert agent._restore_primary_runtime() is True
        assert agent._fallback_activated is False
        assert agent._credential_pool is None
        assert (agent.api_key, agent.client.api_key) == ("sk-alias-r19", "sk-alias-r19")
        assert agent._try_refresh_env_client_credentials() is False
        assert (agent.api_key, agent.client.api_key) == ("sk-alias-r19", "sk-alias-r19")
    finally:
        agent.release_clients()


def test_fallback_anthropic_refresh_does_not_overwrite_explicit_primary_runtime_snapshot(tmp_path, monkeypatch):
    """Primary Anthropic claude-opus-4 with explicit alias key matching ANTHROPIC_API_KEY initially:
    a 401 refresh on same-provider fallback claude-sonnet-4 must update the active fallback SDK
    without mutating _primary_runtime, so restore_primary_runtime() restores the explicit alias key."""
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-same")
    monkeypatch.delenv("ANTHROPIC_TOKEN", raising=False)
    agent = AIAgent(
        model="claude-opus-4", provider="anthropic", requested_provider="anthropic",
        base_url="https://api.anthropic.com", api_mode="anthropic_messages",
        api_key="sk-ant-api03-same", explicit_route_api_key=True,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        agent._fallback_activated = True
        agent.model = "claude-sonnet-4"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-rotated")
        assert agent._try_refresh_anthropic_client_credentials() is True
        assert (agent.api_key, agent._anthropic_api_key, agent._anthropic_client.api_key) == (
            "sk-ant-api03-rotated", "sk-ant-api03-rotated", "sk-ant-api03-rotated",
        )
        assert agent._primary_runtime["anthropic_api_key"] == "sk-ant-api03-same"
        assert agent._primary_runtime["api_key"] == "sk-ant-api03-same"

        assert agent._restore_primary_runtime() is True
        assert (agent.model, agent.api_key, agent._anthropic_api_key, agent._anthropic_client.api_key) == (
            "claude-opus-4", "sk-ant-api03-same", "sk-ant-api03-same", "sk-ant-api03-same",
        )
    finally:
        agent.release_clients()


@pytest.mark.parametrize("case", ["custom_beta", "anthropic"])
def test_explicit_route_api_key_restore_ignores_attached_fallback_pool_cooldown(tmp_path, monkeypatch, case):
    """When a same-provider fallback attaches a credential pool whose entry is cooling down for the
    primary model, restore_primary_runtime() on an explicit_route_api_key=True primary must not let
    that fallback pool block restoration (the primary has its own explicit key and cooldown=0)."""
    import time
    from agent.credential_pool import CredentialPool, PooledCredential
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    if case == "custom_beta":
        url = "https://beta-r20.example.test/v1"
        cfg = {"providers": {"beta": {"api": url, "transport": "chat_completions"}}}
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        kwargs = dict(
            model="corp/gpt-5.4", provider="custom", requested_provider="custom:beta",
            base_url=url, api_mode="chat_completions", api_key="sk-alias-r20",
        )
        pool_provider, fb_model = "beta", "corp/gpt-5.4-mini"
    else:
        url = "https://api.anthropic.com"
        kwargs = dict(
            model="claude-opus-4", provider="anthropic", requested_provider="anthropic",
            base_url=url, api_mode="anthropic_messages", api_key="sk-ant-alias-r20",
        )
        pool_provider, fb_model = "anthropic", "claude-sonnet-4"

    agent = AIAgent(
        **kwargs, explicit_route_api_key=True,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        cooled = PooledCredential(
            provider=pool_provider, id="p0", label="fb-key", source="manual",
            auth_type="api_key", access_token="sk-fb-pool", priority=0, base_url=url,
            model_cooldowns={kwargs["model"]: time.time() + 300},
        )
        fb_pool = CredentialPool(pool_provider, [cooled])
        assert (fb_pool.next_available_at(model=kwargs["model"]) or 0) > time.time()
        agent._fallback_activated = True
        agent._rate_limited_until = 0
        agent.model = fb_model
        agent._credential_pool = fb_pool
        assert agent._restore_primary_runtime() is True
        assert agent._fallback_activated is False
        assert agent._credential_pool is None
        assert (agent.model, agent.api_key) == (kwargs["model"], kwargs["api_key"])
    finally:
        agent.release_clients()


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_api_server_anthropic_custom_alias_with_unregistered_url_keeps_anthropic_sdk(
    tmp_path, monkeypatch, openai_runtime
):
    """Compatibility regression guard: providers.alpha with transport=anthropic_messages and
    Claude, plus a model_routes alias specifying its own api_key and a new unregistered URL B
    (no providers: entry), must keep anthropic_messages / Anthropic SDK on B on both direct
    _create_agent and frozen-policy session turns (never degrading to chat_completions / OpenAI)."""
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import GatewayRunner, _runtime_agent_kwargs
    from gateway.session_api_turn import api_execution, prepare_api_runtime
    from gateway.session_worker_construct import route_runtime
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    url_a, url_b = "https://alpha-anth.example.test", "https://unregistered-b.example.test"
    cfg = {
        "model": {"provider": "custom:alpha", "default": "claude-sonnet-4", "base_url": url_a, "openai_runtime": openai_runtime},
        "providers": {"alpha": {"api": url_a, "transport": "anthropic_messages", "key_env": KEY_ENV}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    route = {"base_url": url_b, "api_key": "sk-alias-b"}

    # 1. Direct APIServerAdapter._create_agent path.
    direct = adapter._create_agent(route=route)
    try:
        assert (direct.api_mode, direct._anthropic_base_url, direct.api_key) == ("anthropic_messages", url_b, "sk-alias-b")
        assert str(direct._anthropic_client.base_url).rstrip("/") == url_b
        assert type(direct._anthropic_client).__name__ == "Anthropic" and direct.client is None
    finally:
        direct.release_clients()

    # 2. Frozen-policy session API turn (route_runtime -> prepare_api_runtime -> AIAgent).
    policy = _policy_for(tmp_path, cfg)
    frozen, model = policy.effective()
    rt_raw, _ = route_runtime(policy, frozen, model, None, fallback=False)
    rt_kwargs = _runtime_agent_kwargs(rt_raw, include_route_metadata=True)
    tok = api_execution.set({"adapter": adapter, "settings": {"route": route}})
    try:
        model, rt_kwargs = prepare_api_runtime(model, rt_kwargs)
    finally:
        api_execution.reset(tok)
    turn = GatewayRunner._resolve_turn_agent_config(SimpleNamespace(_service_tier=None), "hi", model, rt_kwargs)
    session_agent = AIAgent(
        model=turn["model"], **turn["runtime"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert (session_agent.api_mode, session_agent._anthropic_base_url, session_agent.api_key) == (
            "anthropic_messages", url_b, "sk-alias-b",
        )
        assert str(session_agent._anthropic_client.base_url).rstrip("/") == url_b
        assert type(session_agent._anthropic_client).__name__ == "Anthropic" and session_agent.client is None
    finally:
        session_agent.release_clients()
