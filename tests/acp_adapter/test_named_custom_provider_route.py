"""A resumed ACP session must re-resolve its named provider, not fall back (#139908).

Three coupled defects sent a resumed turn's credentials to an endpoint the session never
used: ``_persist`` stored the resolved KIND (``custom``) instead of the named route
(``custom:<name>``); ``_make_agent`` swallowed the unresolvable-bare-kind AuthError and
rebuilt on the config-default endpoint; and ``_switch_model(keep_endpoint=True)`` treated
an empty provider as "unchanged", pinning that wrong base_url under the new provider's key.
"""

import json
from types import SimpleNamespace

import pytest

from acp_adapter.session import SessionManager
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session


def _agent(**attrs):
    fields = {"model": "some-model", "provider": "custom",
              "base_url": "http://127.0.0.1:9001/v1", "api_mode": "chat"}
    fields.update(attrs)
    return SimpleNamespace(**fields)


def test_persist_stores_the_named_route_not_the_bare_kind(tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    manager = SessionManager(db=db, agent_factory=lambda: _agent(provider_route="custom:gw"))
    state = manager.create_session(cwd=str(tmp_path))
    state.history.append({"role": "user", "content": "turn 1 on endpoint A"})
    manager.save_session(state.session_id)
    meta = json.loads(session_row(db, state.session_id)["model_config"])
    assert meta["provider"] == "custom:gw"
    db.close()


def test_persist_falls_back_to_the_kind_without_a_route(tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    manager = SessionManager(db=db, agent_factory=lambda: _agent())
    state = manager.create_session(cwd=str(tmp_path))
    state.history.append({"role": "user", "content": "compat"})
    manager.save_session(state.session_id)
    assert json.loads(session_row(db, state.session_id)["model_config"])["provider"] == "custom"
    db.close()


def _patch_resolution(monkeypatch, *, runtime=None, error=None):
    monkeypatch.setattr("hermes_cli.config.load_config",
                        lambda: {"model": {"default": "some-model", "provider": "custom:home"}, "agent": {}})
    monkeypatch.setattr("tools.toolsets._get_platform_tools", lambda cfg, platform: set())
    monkeypatch.setattr("tools.toolsets.enabled_mcp_server_names", lambda cfg: set())
    monkeypatch.setattr("hermes_constants.resolve_reasoning_config", lambda cfg, model: None)
    monkeypatch.setattr("hermes_cli.mcp_startup.ensure_mcp_discovery_before_agent_build",
                        lambda **_kw: None)
    built: list[dict] = []

    def _fake_agent(**kwargs):
        built.append(kwargs)
        return _agent()

    monkeypatch.setattr("run_agent.AIAgent", _fake_agent)

    def _resolve(*, requested=None, **_kw):
        if error is not None:
            raise error
        return runtime or {"provider": "custom", "api_mode": "chat", "base_url": "http://a/v1",
                           "api_key": "k", "credential_pool": None, "command": None, "args": []}

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", _resolve)
    return built


def test_make_agent_stamps_the_resolved_named_route(monkeypatch, tmp_path):
    built = _patch_resolution(monkeypatch)
    db = open_persistence(profile_scope(home=tmp_path))
    manager = SessionManager(db=db, agent_factory=None)
    agent = manager._make_agent(session_id="s-route", cwd=str(tmp_path), requested_provider="custom:gw")
    assert agent.provider_route == "custom:gw"
    assert built[0]["provider"] == "custom"  # AIAgent still gets the bare kind
    db.close()


def test_make_agent_fails_closed_when_a_named_request_cannot_resolve(monkeypatch, tmp_path):
    from hermes_cli.auth import AuthError

    _patch_resolution(monkeypatch, error=AuthError(
        "provider 'custom' resolved without credentials (no endpoint or API key configured). "
        "If this is a named custom provider, use its real name (see providers: in config.yaml).",
        provider="custom", code="missing_api_key"))
    db = open_persistence(profile_scope(home=tmp_path))
    manager = SessionManager(db=db, agent_factory=None)
    # The explicit request surfaces its error instead of silently rebuilding on the
    # config-default endpoint (a different endpoint, later sent the target provider's key).
    with pytest.raises(AuthError, match="use its real name"):
        manager._make_agent(session_id="s-closed", cwd=str(tmp_path), requested_provider="custom")
    db.close()


def test_restore_of_a_legacy_bare_kind_row_fails_closed(monkeypatch, tmp_path):
    from hermes_cli.auth import AuthError

    _patch_resolution(monkeypatch, error=AuthError(
        "provider 'custom' resolved without credentials", provider="custom", code="missing_api_key"))
    # The recorded endpoint belongs to no configured custom provider, so the recovery
    # lookup finds nothing and the bare kind stays unresolvable.
    monkeypatch.setattr("hermes_cli.runtime_provider_custom.find_custom_provider_identity",
                        lambda _base_url: None)
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "legacy", "acp", model="some-model",
                 model_config={"cwd": str(tmp_path), "provider": "custom",
                               "base_url": "http://127.0.0.1:9001/v1", "api_mode": "chat"},
                 cwd=str(tmp_path))
    seed_messages(db, "legacy", {"role": "user", "content": "turn 1 on endpoint A"})
    manager = SessionManager(db=db, agent_factory=None)
    assert manager._restore("legacy") is None  # resume refuses rather than mispair key/endpoint
    db.close()


def test_restore_recovers_a_bare_kind_row_from_its_recorded_endpoint(monkeypatch, tmp_path):
    """A row persisted by the old code carries the bare kind plus the endpoint it actually
    used (#142714): the recorded base_url maps back to the configured identity, so the
    session restores onto that endpoint instead of refusing to resume — and the next
    persist stores the recovered name, ending the downgrade-retry loop."""
    _patch_resolution(monkeypatch)
    monkeypatch.setattr("hermes_cli.runtime_provider_custom.find_custom_provider_identity",
                        lambda _base_url: "custom:gw")
    requested: list[str] = []

    def _resolve(**kwargs):
        requested.append(str(kwargs.get("requested")))
        return {"provider": "custom", "api_mode": "chat", "base_url": "http://a/v1",
                "api_key": "k", "credential_pool": None, "command": None, "args": []}

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", _resolve)

    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "recoverable", "acp", model="some-model",
                 model_config={"cwd": str(tmp_path), "provider": "custom",
                               "base_url": "http://a/v1", "api_mode": "chat"},
                 cwd=str(tmp_path))
    seed_messages(db, "recoverable", {"role": "user", "content": "turn 1 on endpoint A"})
    manager = SessionManager(db=db, agent_factory=None)
    state = manager._restore("recoverable")
    assert state is not None
    assert requested == ["custom:gw"]  # resolved by the recovered identity, not the bare kind
    assert state.agent.provider_route == "custom:gw"  # the next persist stores it named
    db.close()


def test_restore_on_a_shared_url_builds_the_agent_for_the_healed_entry(monkeypatch, tmp_path):
    """Two entries on one relay URL (#143568): the row heals to the entry serving its model, and the
    agent is built for that entry: its key, its pool and its extra_headers, not the URL's first entry's."""
    from hermes_constants import get_hermes_home
    relay = "https://relay.example.test/v1"
    entries = {name: {"api": relay, "api_key": key, "discover_models": False, "models": {model: {}},
                      "extra_headers": {"X-Account": name}}
               for name, key, model in (("77-api", "glm-key", "glm-5.3"),
                                        ("77-api-deepseek", "ds-key", "DeepSeek-V4.1-Flash"))}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(
        {"model": {"provider": "custom:77-api", "default": "glm-5.3"}, "providers": entries}))
    agent = SessionManager(db=None, agent_factory=None)._make_agent(
        session_id="s-shared", cwd=str(tmp_path), model="DeepSeek-V4.1-Flash", requested_provider="custom",
        base_url=relay)
    assert agent.api_key == "ds-key"
    assert getattr(agent._credential_pool, "provider", None) == "custom:77-api-deepseek"
    assert agent._client_kwargs["default_headers"]["X-Account"] == "77-api-deepseek"


def test_restore_of_a_bare_row_both_entries_serve_keeps_the_bare_blocks_account(tmp_path):
    """Both same-URL entries serve the row's model: the one holding the bare block's key is the
    account the session ran on, not the first in config order."""
    from hermes_constants import get_hermes_home
    relay = "https://relay.example.test/v1"
    entries = {name: {"api": relay, "api_key": f"{name}-key", "discover_models": False, "models": {"m": {}}}
               for name in ("first", "second")}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(
        {"model": {"provider": "custom", "base_url": relay, "default": "m", "api_key": "second-key"},
         "providers": entries}))
    agent = SessionManager(db=None, agent_factory=None)._make_agent(
        session_id="s-tie", cwd=str(tmp_path), model="m", requested_provider="custom", base_url=relay)
    assert agent.api_key == "second-key"
    assert agent.provider_route == "custom:second"


def test_switch_model_never_pins_the_endpoint_for_an_unknown_provider(monkeypatch):
    from acp_adapter.server import HermesACPAgent
    from hermes_cli.model_switch import ModelSwitchResult

    monkeypatch.setattr("hermes_cli.config.load_config", dict)
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **_kw: ModelSwitchResult(
        success=True, new_model="some-model", target_provider="custom:gw"))
    monkeypatch.setattr("hermes_cli.observability.shared_metrics_events.record_model_switch",
                        lambda **_kw: None)
    made: dict = {}

    class _SM:
        def _make_agent(self, **kw):
            made.update(kw)
            return _agent()

        def save_session(self, sid):
            pass

    agent = HermesACPAgent(session_manager=_SM())
    # A resume that fell back leaves provider empty; that must not keep the stale base_url
    # while the switch hands the new provider's credentials to _make_agent.
    state = SimpleNamespace(session_id="s1", cwd=".", model="some-model",
                            agent=_agent(provider="", provider_route=None, base_url="http://wrong/v1"))
    agent._switch_model(state, "custom:gw:some-model", keep_endpoint=True)
    assert "base_url" not in made  # endpoint re-resolved from the named provider, not pinned

    # Same named provider on both sides still carries the endpoint over.
    made.clear()
    state.agent = _agent(provider_route="custom:gw", base_url="http://right/v1")
    agent._switch_model(state, "custom:gw:some-model", keep_endpoint=True)
    assert made["base_url"] == "http://right/v1"


def test_restore_never_pairs_the_resolved_key_with_a_foreign_recorded_endpoint(monkeypatch, tmp_path):
    """A poisoned row (#142714) whose bare kind still resolves (``model.provider: custom`` with a
    configured endpoint and key) must not send that key to the recorded foreign origin: the
    resolved endpoint owns the credential, so it wins over the row's base_url."""
    built = _patch_resolution(monkeypatch, runtime={
        "provider": "custom", "api_mode": "chat_completions", "base_url": "https://api.cheap.test/v1",
        "api_key": "cheap-key", "credential_pool": None, "command": None, "args": []})
    monkeypatch.setattr("hermes_cli.runtime_provider_custom.find_custom_provider_identity",
                        lambda _base_url: None)
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "poisoned", "acp", model="some-model",
                 model_config={"cwd": str(tmp_path), "provider": "custom",
                               "base_url": "https://api.x.ai/v1/", "api_mode": "chat_completions"},
                 cwd=str(tmp_path))
    seed_messages(db, "poisoned", {"role": "user", "content": "turn 1"})
    manager = SessionManager(db=db, agent_factory=None)
    assert manager._restore("poisoned") is not None
    assert built[-1]["api_key"] == "cheap-key"
    assert built[-1]["base_url"] == "https://api.cheap.test/v1"
    db.close()


def test_make_agent_keeps_a_same_origin_recorded_endpoint(monkeypatch, tmp_path):
    built = _patch_resolution(monkeypatch, runtime={
        "provider": "custom", "api_mode": "chat_completions", "base_url": "https://gw.test/v1",
        "api_key": "k", "credential_pool": None, "command": None, "args": []})
    manager = SessionManager(db=None, agent_factory=None)
    manager._make_agent(session_id="s-same", cwd=str(tmp_path), requested_provider="custom:gw",
                        base_url="https://gw.test:443/openai/v1")
    assert built[-1]["base_url"] == "https://gw.test:443/openai/v1"


@pytest.mark.parametrize("configured,resolved", [("auto", "openrouter"), ("claude", "anthropic")])
def test_persist_keeps_the_resolved_built_in_provider(monkeypatch, tmp_path, configured, resolved):
    """Only the bare ``custom`` kind loses its entry name. Persisting ``auto`` or an alias instead
    of the provider the agent resolved makes a resume re-run detection and move the session."""
    _patch_resolution(monkeypatch, runtime={
        "provider": resolved, "api_mode": "chat_completions", "base_url": "https://api.test/v1",
        "api_key": "k", "credential_pool": None, "command": None, "args": []})
    monkeypatch.setattr("hermes_cli.config.load_config",
                        lambda: {"model": {"default": "some-model", "provider": configured}, "agent": {}})
    monkeypatch.setattr("run_agent.AIAgent", lambda **kw: _agent(provider=kw["provider"], base_url=kw["base_url"]))
    db = open_persistence(profile_scope(home=tmp_path))
    manager = SessionManager(db=db, agent_factory=None)
    state = manager.create_session(cwd=str(tmp_path))
    state.history.append({"role": "user", "content": "turn 1"})
    manager.save_session(state.session_id)
    assert json.loads(session_row(db, state.session_id)["model_config"])["provider"] == resolved
    db.close()


def test_switch_model_compares_an_alias_session_by_its_resolved_provider(monkeypatch, tmp_path):
    """A ``claude`` session runs on ``anthropic``: /model must seed switch_model with that, or
    ``keep_endpoint`` never matches switch_model's canonical target."""
    from acp_adapter.server import HermesACPAgent

    _patch_resolution(monkeypatch, runtime={
        "provider": "anthropic", "api_mode": "anthropic_messages", "base_url": "https://api.test",
        "api_key": "k", "credential_pool": None, "command": None, "args": []})
    monkeypatch.setattr("run_agent.AIAgent", lambda **kw: _agent(provider=kw["provider"], base_url=kw["base_url"]))
    manager = SessionManager(db=open_persistence(profile_scope(home=tmp_path)), agent_factory=None)
    live = manager._make_agent(session_id="s-alias", cwd=str(tmp_path), requested_provider="claude")
    seen: dict = {}

    def _switch(**kw):
        seen.update(kw)
        raise RuntimeError("stop after seeding")

    monkeypatch.setattr("hermes_cli.model_switch.switch_model", _switch)
    state = SimpleNamespace(session_id="s-alias", cwd=".", model="some-model", agent=live)
    with pytest.raises(RuntimeError, match="stop after seeding"):
        HermesACPAgent(session_manager=manager)._switch_model(state, "other-model", keep_endpoint=True)
    assert seen["current_provider"] == "anthropic"


def test_restore_keeps_a_withheld_bare_custom_row_off_the_same_url_sibling_entry(monkeypatch, tmp_path):
    """A bare ``custom`` model block with its own key beside another account's entry on the same URL
    restores as bare ``custom``, never as that sibling entry (and its key)."""
    _patch_resolution(monkeypatch)
    url = "https://relay.test/v1"
    config = {"model": {"default": "some-model", "provider": "custom", "base_url": url, "api_key": "own-key-1111"},
              "providers": {"second": {"name": "Second", "base_url": url, "api_key": "second-key-2222"}},
              "agent": {}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)
    home = tmp_path / "hh"
    home.mkdir()
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    requested: list[str] = []

    def _resolve(**kwargs):
        requested.append(str(kwargs.get("requested")))
        return {"provider": "custom", "api_mode": "chat_completions", "base_url": url,
                "api_key": "own-key-1111", "credential_pool": None, "command": None, "args": []}

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", _resolve)
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "withheld", "acp", model="some-model",
                 model_config={"cwd": str(tmp_path), "provider": "custom", "base_url": url,
                               "api_mode": "chat_completions"}, cwd=str(tmp_path))
    seed_messages(db, "withheld", {"role": "user", "content": "turn 1"})
    assert SessionManager(db=db, agent_factory=None)._restore("withheld") is not None
    assert requested == ["custom"]
    db.close()
