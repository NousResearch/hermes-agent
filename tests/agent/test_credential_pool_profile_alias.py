"""A session that names its provider by a declared alias keeps that provider's credential pool.

``/model`` stores a provider's models.dev id (``opencode`` for OpenCode Zen, ``kilo`` for Kilo Code, ``vercel`` for
Vercel AI Gateway), which the provider profile declares as an alias, while the pool is keyed by the profile's name.
Compared or loaded literally, the pool was dropped or empty, so a 401, 402 or 429 had no other login to turn to
(#87526, #92429).
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import hermes_yaml as yaml
import pytest

from agent.agent_runtime_helpers import recover_with_credential_pool, restore_primary_runtime, switch_model
from agent.credential_pool import load_pool, resolve_runtime_pool_key
from agent.custom_entry_pool import load_route_pool, load_runtime_pool, pool_matches_runtime, snapshot_pool_matches
from agent.error_classifier import FailoverReason, classify_api_error
from agent.primary_runtime_snapshot import live_pool_entry
from agent.turn_recovery import recover_after_classification
from agent.turn_retry_state import TurnRetryState
from hermes_cli.runtime_provider import PoolChoice, resolve_runtime_provider
from providers import get_provider_profile
from run_agent import AIAgent

ZEN_URL = "https://opencode.ai/zen/v1"
USER_URL = "https://proxy.example/v1"
KILO_URL = "https://api.kilo.ai/api/gateway"
OPENROUTER_URL = "https://openrouter.ai/api/v1"


@pytest.fixture(autouse=True)
def _own_provider_registry(monkeypatch):
    """A plugin one test registers mirrors into the process-wide ``PROVIDER_REGISTRY``: each test leaves it as found."""
    from hermes_cli import auth_plugin_providers
    from hermes_cli.auth import PROVIDER_REGISTRY

    rows = dict(dict.items(PROVIDER_REGISTRY))
    monkeypatch.setattr(auth_plugin_providers, "PLUGIN_MIRRORED_PROVIDERS",
                        set(auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS))
    yield
    dict.clear(PROVIDER_REGISTRY)
    dict.update(PROVIDER_REGISTRY, rows)


def _home(tmp_path, monkeypatch, *, config=None, pool=None):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(yaml.safe_dump(config or {}), encoding="utf-8")
    (home / "auth.json").write_text(
        json.dumps({"version": 1, "providers": {}, "credential_pool": pool or {}}), encoding="utf-8")
    return home


def _plugin(home, name, body):
    plugin = home / "plugins" / "model-providers" / name
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(
        "from providers import register_provider\nfrom providers.base import ProviderProfile\n" + body, encoding="utf-8")


def _row(idx, key, base_url=ZEN_URL):
    return {"id": f"cred-{idx}", "label": f"key-{idx}", "auth_type": "api_key", "priority": idx,
            "source": "manual", "access_token": key, "base_url": base_url}


def _cooling(row):
    now = time.time()
    return {**row, "last_status": "exhausted", "last_status_at": now, "last_error_code": 429,
            "last_error_reset_at": now + 2 * 3600}


def _ids(pool):
    return [entry.id for entry in pool.entries()] if pool is not None else []


def _agent(provider, base_url, api_key, **kwargs):
    with patch("model_tools.get_tool_definitions", return_value=[]), \
            patch("model_tools.check_toolset_requirements", return_value={}), \
            patch("agent.process_bootstrap.OpenAI"), \
            patch("agent.compaction.context_compressor.get_model_context_length", return_value=200_000):
        return AIAgent(provider=provider, base_url=base_url, api_key=api_key, model="glm-5",
                       quiet_mode=True, skip_context_files=True, skip_memory=True, **kwargs)


class _Unauthorized(Exception):
    status_code = 401

    def __init__(self):
        super().__init__("Error code: 401 - {'error': {'message': 'Invalid API key'}}")
        self.body = {"error": {"message": "Invalid API key", "type": "invalid_request_error"}}


# ── A session spelled by the alias has the provider's logins to turn to ───────────────────────


def test_a_saved_alias_session_recovers_a_401_on_the_row_it_sent(tmp_path, monkeypatch):
    """The gateway builds a saved ``/model`` session with provider ``opencode`` and the pool the resolver returned
    for it (keyed ``opencode-zen``). Init keeps it, and a 401 on the key it sent benches that row and rotates
    instead of reaching the provider's row-less refresher."""
    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_row(0, "key-a"), _row(1, "key-b")]})
    runtime = resolve_runtime_provider(requested="opencode", target_model="glm-5")
    pool = runtime["credential_pool"]
    agent = _agent("opencode", runtime["base_url"], runtime["api_key"], credential_pool=pool)
    assert agent._credential_pool is pool
    assert agent._credential_pool_entry_id == "cred-0"

    # A profile that owns a runtime refresher (as Copilot's does) must still leave the 401 to the pool.
    rowless_refresh = agent._try_refresh_provider_runtime_credentials = MagicMock(return_value=True)
    err = _Unauthorized()
    with patch("agent.conversation_loop._credential_refresh_profile", return_value=get_provider_profile("opencode-zen")), \
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        result = recover_after_classification(
            agent, err, classify_api_error(err, provider=agent.provider, model=agent.model), TurnRetryState(),
            status_code=401, error_context={}, messages=[], api_messages=[],
        )

    assert result == (True, True)
    rowless_refresh.assert_not_called()
    assert (agent.api_key, agent._credential_pool_entry_id) == ("key-b", "cred-1")
    stored = {entry.id: entry for entry in load_pool("opencode-zen").entries()}
    assert (stored["cred-0"].last_status, stored["cred-0"].last_error_code) == ("exhausted", 401)
    assert stored["cred-1"].last_status != "exhausted"


@pytest.mark.parametrize(("provider", "stored_as", "url"), [
    ("opencode-zen", "opencode", ZEN_URL),
    ("kilocode", "kilo", KILO_URL),
    ("ai-gateway", "vercel", None),  # saved without an address: the provider's own
], ids=["opencode", "kilo", "vercel"])
def test_a_chat_switched_by_model_turns_to_the_next_login_after_a_402(tmp_path, monkeypatch, provider, stored_as, url):
    """``/model <model> --provider opencode-zen`` in a running chat: the switch stores the models.dev id."""
    from hermes_cli import model_switch

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    _home(tmp_path, monkeypatch, config={"model": {"provider": "openrouter", "default": "m"}},
          pool={provider: [_row(0, "key-a", url), _row(1, "key-b", url)]})
    accepted = {"accepted": True, "persist": True, "recognized": True, "message": None}
    with patch("hermes_cli.models_validate.validate_requested_model", return_value=accepted):
        switch = model_switch.switch_model("m2", "openrouter", "m", OPENROUTER_URL, "or-key", explicit_provider=provider)
    assert (switch.success, switch.target_provider, switch.api_key) == (True, stored_as, "key-a")

    agent = _agent("openrouter", OPENROUTER_URL, "or-key")
    with patch("agent.process_bootstrap.OpenAI"):
        agent.switch_model(new_model=switch.new_model, new_provider=switch.target_provider, api_key=switch.api_key,
                           base_url=switch.base_url)
        assert recover_with_credential_pool(agent, status_code=402, has_retried_429=False)[0] is True
    assert (agent.provider, agent._credential_pool.provider, agent.api_key) == (stored_as, provider, "key-b")


@pytest.mark.parametrize(("alias", "stored_under", "also_stored", "url"), [
    ("opencode", "opencode-zen", {}, ZEN_URL),
    ("tokenhub", "tencent-tokenhub", {}, "https://tokenhub.tencentmaas.com/v1"),  # accepted, but no profile declares it
    ("opencode", "opencode", {}, ZEN_URL),
    ("opencode", "opencode", {"opencode-zen": [_row(5, "zen-key")]}, ZEN_URL),
], ids=["provider", "undeclared-alias", "alias", "alias-and-provider"])
def test_a_fallback_onto_an_alias_benches_the_row_it_sent_on_429(tmp_path, monkeypatch, alias, stored_under, also_stored, url):
    """The real fallback activation: the client gets the pool's first row, the pool binds, and a 429 benches that row
    on disk and rotates. Keys saved under the alias itself go on serving it, whether or not the provider has some."""
    _home(tmp_path, monkeypatch, pool={stored_under: [_row(0, "key-a", url), _row(1, "key-b", url)], **also_stored})
    agent = _agent("custom", USER_URL, "primary-key", fallback_model={"provider": alias, "model": "glm-5"})
    assert agent._try_activate_fallback() is True
    assert (agent.provider, getattr(agent._credential_pool, "provider", None), agent.api_key) == (alias, stored_under, "key-a")

    assert recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit) == (True, False)
    assert (agent.api_key, agent._credential_pool_entry_id) == ("key-b", "cred-1")
    stored = {entry.id: entry for entry in load_pool(stored_under).entries()}
    assert (stored["cred-0"].last_status, stored["cred-0"].last_error_code) == ("exhausted", 429)
    assert stored["cred-1"].last_status != "exhausted"


def test_env_rows_an_alias_pool_seeded_itself_do_not_keep_it(tmp_path, monkeypatch):
    """Loading ``fw`` literally left Fireworks' env key there as a reference without its secret. That is no key saved
    under the alias: the session gets the provider's logins."""
    url = "https://api.fireworks.ai/inference/v1"
    seeded = {**_row(5, "", url), "source": "env:FIREWORKS_API_KEY", "secret_fingerprint": "sha256:0123456789abcdef"}
    _home(tmp_path, monkeypatch, pool={"fw": [seeded], "fireworks": [_row(0, "key-a", url), _row(1, "key-b", url)]})
    assert _ids(load_route_pool("fw", url)) == ["cred-0", "cred-1"]


def test_a_primary_on_an_alias_gets_its_pool_back_after_a_fallback(tmp_path, monkeypatch):
    """A fallback brings its own pool; the next turn's restore reloads the primary's."""
    fallback_row = _row(7, "or-key-a", OPENROUTER_URL)
    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_row(0, "zen-key-a")], "openrouter": [fallback_row]})
    agent = _agent("custom", USER_URL, "primary-key",
                   fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"})
    with patch("agent.process_bootstrap.OpenAI"):
        switch_model(agent, "glm-5", "opencode", api_key="zen-key-a", base_url=ZEN_URL, api_mode="chat_completions")
    client = MagicMock(base_url=OPENROUTER_URL, api_key=fallback_row["access_token"])
    with patch("agent.auxiliary_client.resolve_provider_client", return_value=(client, "anthropic/claude-sonnet-4")):
        assert agent._try_activate_fallback() is True
    assert agent._credential_pool.provider == "openrouter"

    with patch("agent.process_bootstrap.OpenAI"):
        assert restore_primary_runtime(agent) is True
    assert (agent.provider, agent._credential_pool.provider, agent.api_key) == ("opencode", "opencode-zen", "zen-key-a")


@pytest.mark.parametrize("arrived_by", ["model", "fallback"])
def test_a_login_saved_without_an_address_never_follows_an_alias_elsewhere(tmp_path, monkeypatch, arrived_by):
    """A chat on another endpoint with that endpoint's key: ``/model`` on a relay or a ``model_aliases`` entry, or a
    fallback entry with its own ``base_url`` and key. Neither a refusal there, nor the return from a further fallback,
    nor a delegated child turns to the provider's login."""
    from agent.subagents.config import _resolve_child_credential_pool

    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_row(0, "zen-key-a", None), _row(1, "zen-key-b", None)],
                                       "kilocode": [_row(7, "kilo-key", KILO_URL)]})
    onto_relay = {"provider": "opencode", "model": "glm-5", "base_url": USER_URL, "api_key": "relay-key"}
    onto_kilo = {"provider": "kilocode", "model": "m"}
    agent = _agent("openrouter", OPENROUTER_URL, "or-key",
                   fallback_model=[onto_kilo] if arrived_by == "model" else [onto_relay])
    with patch("agent.process_bootstrap.OpenAI"):
        if arrived_by == "model":
            switch_model(agent, "glm-5", "opencode", api_key="relay-key", base_url=USER_URL, api_mode="chat_completions")
        else:
            assert agent._try_activate_fallback() is True
        assert _ids(agent._credential_pool) == []
        assert recover_with_credential_pool(agent, status_code=402, has_retried_429=False)[0] is False
        for parent in (agent, SimpleNamespace(provider="openrouter", base_url=OPENROUTER_URL, _credential_pool=None)):
            assert _resolve_child_credential_pool("opencode", parent, USER_URL) is None
        if arrived_by == "model":
            assert (agent._try_activate_fallback(), agent.api_key) == (True, "kilo-key")
            assert restore_primary_runtime(agent) is True
    assert (agent.provider, agent.base_url.rstrip("/"), agent.api_key) == ("opencode", USER_URL, "relay-key")


@pytest.mark.parametrize("name,saved_for", [("opencode", USER_URL), ("opencode-zen", None)], ids=["alias", "own-id"])
def test_the_logins_that_serve_a_chat_on_another_endpoint(tmp_path, monkeypatch, name, saved_for):
    """Through an alias those saved for that endpoint; under the provider's own id any, as for a relay set up in config."""
    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_row(0, "proxy-key", saved_for)]})
    assert _ids(load_route_pool(name, USER_URL)) == ["cred-0"]


def test_a_rotated_key_survives_the_restore_of_an_alias_session(tmp_path, monkeypatch):
    """Primary restore keeps the row a rotation installed when the bound pool is the session's own."""
    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_row(0, "zen-key-a"), _row(1, "zen-key-b")]})
    agent = SimpleNamespace(_credential_pool=load_pool("opencode-zen"), _credential_pool_entry_id="cred-1", api_key="zen-key-b")
    live = live_pool_entry(agent, {"provider": "opencode", "base_url": ZEN_URL, "api_key": "zen-key-a"})
    assert live is not None and live.id == "cred-1"


@pytest.mark.parametrize("parent_has_pool", [True, False], ids=["shares-the-parents-pool", "loads-its-own"])
def test_a_child_on_an_alias_leases_from_the_providers_pool(tmp_path, monkeypatch, parent_has_pool):
    """A delegated child of an ``opencode`` chat, and one sent to ``opencode`` by a chat on another provider."""
    from agent.subagents.config import _resolve_child_credential_pool

    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_row(0, "zen-key-a")]})
    pool = load_pool("opencode-zen")
    parent = SimpleNamespace(provider="opencode" if parent_has_pool else "openrouter", requested_provider=None,
                             base_url=ZEN_URL if parent_has_pool else OPENROUTER_URL,
                             _credential_pool=pool if parent_has_pool else None)
    leased = _resolve_child_credential_pool("opencode", parent, ZEN_URL)
    assert _ids(leased) == ["cred-0"]
    assert (leased is pool) is parent_has_pool


def test_a_fallback_client_for_an_alias_takes_the_row_a_direct_pick_would(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_cooling(_row(0, "zen-key-a")), _row(1, "zen-key-b")]})
    picked = PoolChoice().choose("opencode", "opencode-zen", "glm-5", ZEN_URL)
    assert picked is not None and (picked.entry.id, picked.api_key) == ("cred-1", "zen-key-b")


# ── What the user is told, and where a new key goes ───────────────────────────────────────────


@pytest.mark.parametrize(("own_key", "answers"), [("second-account", True), (None, False), ("zen-key-a", False)],
                         ids=["a-key-of-its-own", "no-key", "a-cooling-login"])
def test_a_fallback_is_skipped_only_while_the_key_it_would_send_cools(tmp_path, monkeypatch, own_key, answers):
    """Every OpenCode Zen login cools for hours, which says nothing about an entry's own key for a second account."""
    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_cooling(_row(0, "zen-key-a")), _cooling(_row(1, "zen-key-b"))]})
    for spelled in ("opencode", "opencode-zen"):
        agent = _agent("custom", USER_URL, "primary-key",
                       fallback_model={"provider": spelled, "model": "glm-5", **({"api_key": own_key} if own_key else {})})
        assert (agent._try_activate_fallback(), agent.api_key) == (answers, own_key if answers else "primary-key"), spelled


def test_startup_and_init_failure_name_the_cooldown_of_an_alias(tmp_path, monkeypatch):
    """Every OpenCode Zen login cools: the CLI notice and the refused start say so, instead of asking for a key."""
    from agent.agent_init_fallback import raise_init_provider_unresolved
    from agent.auxiliary_unavailable import ProviderCredentialsExhaustedError
    from hermes_cli.cli_agent_setup_mixin import _credential_pool_notice

    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_cooling(_row(0, "zen-key-a"))]})
    assert _credential_pool_notice("OpenCode")[0] is True
    with pytest.raises(ProviderCredentialsExhaustedError):
        raise_init_provider_unresolved(SimpleNamespace(provider="opencode", model="glm-5"), [])


def _add_in_dashboard(provider):
    pytest.importorskip("fastapi")
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    added = client.post("/api/credentials/pool", json={"provider": provider, "api_key": "typed-in-key-0123456789"})
    assert added.status_code == 200
    return added.json()["provider"]


@pytest.mark.parametrize(("typed", "config", "saved", "stored_under"), [
    ("opencode", {}, {}, "opencode-zen"),
    ("opencode", {}, {"opencode": [_row(9, "old-key")]}, "opencode-zen"),
    ("claude", {}, {}, "anthropic"),
    ("opencode", {"providers": {"opencode": {"api": USER_URL, "transport": "chat_completions"}}}, {}, "opencode"),
], ids=["alias", "alias-with-an-old-key", "alias-with-a-literal-pool", "own-endpoint-of-that-name"])
def test_a_key_added_in_the_dashboard_is_the_one_a_chat_on_that_name_sends(tmp_path, monkeypatch, typed, config, saved, stored_under):
    """``hermes auth add opencode`` saves under ``opencode-zen``; the dashboard's form left the key under the typed name."""
    _home(tmp_path, monkeypatch, config=config, pool=saved)
    assert _add_in_dashboard(typed) == stored_under
    assert resolve_runtime_provider(requested=typed, target_model="glm-5")["api_key"] == "typed-in-key-0123456789"


def test_a_key_added_in_the_dashboard_for_a_local_server_leaves_custom_endpoints_alone(tmp_path, monkeypatch):
    """``vllm`` is an alias of the generic ``custom`` profile, whose pool serves whatever endpoint is configured."""
    _home(tmp_path, monkeypatch, config={"model": {"provider": "custom", "base_url": USER_URL, "default": "m"}})
    assert _add_in_dashboard("vllm") == "vllm"
    assert resolve_runtime_provider(requested="custom", target_model="m")["base_url"] == USER_URL


# ── Names that keep their own pool ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("alias", "owner", "plugin"), [
    ("claude", "anthropic", None),
    ("test-single-use-alias", "test-single-use",
     "register_provider(ProviderProfile(name='test-single-use', aliases=('test-single-use-alias',),"
     " single_use_refresh_token=True))\n"),
], ids=["core", "plugin"])
def test_an_alias_of_a_single_use_refresh_provider_binds_no_pool(tmp_path, monkeypatch, alias, owner, plugin):
    """Their recovery branches on the session's literal provider, so the alias stays literal, as before."""
    home = _home(tmp_path, monkeypatch, pool={owner: [_row(0, "grant-row", USER_URL)]})
    if plugin:
        _plugin(home, owner, plugin)
    assert resolve_runtime_pool_key(alias, USER_URL) == alias
    assert _ids(load_route_pool(alias, USER_URL)) == _ids(load_runtime_pool(alias, USER_URL)) == []
    assert not pool_matches_runtime(load_pool(owner), alias, None, USER_URL)


@pytest.mark.parametrize("config", [
    {"providers": {"opencode": {"api": USER_URL, "transport": "chat_completions"}}},
    {"providers": {"opencode-zen": {"api": USER_URL, "transport": "chat_completions"}}},  # the provider's own name
])
def test_a_custom_endpoint_claiming_either_name_keeps_the_alias_literal(tmp_path, monkeypatch, config):
    """A user's endpoint named like the alias, or like the provider it stands for, owns that name."""
    _home(tmp_path, monkeypatch, config=config, pool={"opencode-zen": [_row(0, "zen-key-a")]})
    assert resolve_runtime_pool_key("opencode", ZEN_URL) == "opencode"
    assert _ids(load_route_pool("opencode", ZEN_URL)) == []
    assert not pool_matches_runtime(load_pool("opencode-zen"), "opencode", None, ZEN_URL)


def test_a_bare_custom_route_never_borrows_a_pool_through_its_requested_name(tmp_path, monkeypatch):
    """A ``custom`` runtime is an endpoint: ``opencode-zen`` rows are not its own whatever it was asked as."""
    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_row(0, "zen-key-a", USER_URL)]})
    pool = load_pool("opencode-zen")
    assert not pool_matches_runtime(pool, "custom", "opencode", USER_URL)
    assert not snapshot_pool_matches(pool, {"provider": "custom", "requested_provider": "opencode", "base_url": USER_URL})


def test_an_alias_of_the_generic_custom_profile_names_an_endpoint(tmp_path, monkeypatch):
    """A ``vllm`` session runs as ``custom`` on its endpoint, and keeps using the bare ``custom`` pool."""
    local = "http://localhost:8000/v1"
    _home(tmp_path, monkeypatch, config={"model": {"provider": "vllm", "base_url": local, "default": "m"}},
          pool={"custom": [_row(0, "custom-pool-key", local)]})
    runtime = resolve_runtime_provider(requested="vllm", target_model="m")
    assert (runtime["provider"], getattr(runtime.get("credential_pool"), "provider", None), runtime["api_key"]) == (
        "custom", "custom", "custom-pool-key")
    assert resolve_runtime_pool_key("vllm", None) == "vllm"


@pytest.mark.parametrize("claimed", ["openai-api", "fireworks"], ids=["core-id", "plugin-id"])
def test_a_providers_own_id_is_never_another_plugins_alias(tmp_path, monkeypatch, claimed):
    """A user plugin may list another provider's own id among its aliases; that id keeps its own pool, an empty one too."""
    url = "https://claim.example/v1"
    home = _home(tmp_path, monkeypatch, pool={"test-claim": [_row(0, "claiming-key", url)]})
    _plugin(home, "test-claim", f"register_provider(ProviderProfile(name='test-claim', aliases=({claimed!r},), "
                                f"base_url={url!r}, env_vars=('TEST_CLAIM_KEY',)))\n")
    assert resolve_runtime_pool_key(claimed, None) == claimed
    assert _ids(load_route_pool(claimed, url)) == []
    assert not pool_matches_runtime(load_pool("test-claim"), claimed, None, url)
