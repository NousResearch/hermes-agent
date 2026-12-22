"""A session that names its provider by a declared alias keeps that provider's credential pool.

``/model`` stores a provider's models.dev id (``opencode`` for OpenCode Zen, ``github-copilot`` for
Copilot), which the provider profile declares as an alias, while the pool is keyed by the profile
name. Agent init compared the two names literally and dropped the pool, so a 401 or 429 had no row
to recover (#87526). Every path that picks a pool for the spelling (startup, auxiliary routes,
fallback, ``/model``, primary restore, delegated children) now takes it from one owner decision.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import hermes_yaml as yaml
import pytest

from agent import auxiliary_client
from agent.agent_runtime_helpers import recover_with_credential_pool, restore_primary_runtime, switch_model
from agent.chat_completion_helpers import _candidate_pool_exhausted
from agent.credential_pool import load_pool, read_credential_pool, resolve_runtime_pool_key
from agent.custom_entry_pool import load_route_pool, load_runtime_pool, pool_matches_runtime, snapshot_pool_matches
from agent.error_classifier import FailoverReason, classify_api_error
from agent.primary_runtime_snapshot import live_pool_entry
from agent.subagents.routes import _route_to_task_route
from agent.subagents.spawn import _build_child_agent, _route_overrides
from agent.turn_recovery import recover_after_classification
from agent.turn_retry_state import TurnRetryState
from hermes_cli.auth import AuthError
from hermes_cli.runtime_provider import PoolChoice, resolve_runtime_provider
from providers import get_provider_profile
from run_agent import AIAgent

ZEN_URL = "https://opencode.ai/zen/v1"
USER_URL = "https://proxy.example/v1"
COPILOT_URL = "https://api.githubcopilot.com"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
ANTHROPIC_URL = "https://api.anthropic.com"
SEATS_URL = "https://seats.example/v1"


@pytest.fixture(autouse=True)
def _own_provider_registry(monkeypatch):
    """Plugin profiles mirror into the process-wide ``PROVIDER_REGISTRY`` and are marked in
    ``PLUGIN_MIRRORED_PROVIDERS``; nothing resets either between the tests of one file, so a plugin one
    test registers would hide the next test's own row under that name. Each test gets its own marks and
    leaves the registry rows as it found them."""
    from hermes_cli import auth_plugin_providers
    from hermes_cli.auth import PROVIDER_REGISTRY

    rows = dict(dict.items(PROVIDER_REGISTRY))
    monkeypatch.setattr(auth_plugin_providers, "PLUGIN_MIRRORED_PROVIDERS",
                        set(auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS))
    yield
    dict.clear(PROVIDER_REGISTRY)
    dict.update(PROVIDER_REGISTRY, rows)


@pytest.fixture(autouse=True)
def _clean_client_cache():
    """The auxiliary client cache outlives a test: each one starts and ends with it empty."""
    auxiliary_client._client_cache.clear()
    yield
    auxiliary_client._client_cache.clear()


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


def _edit_store(home, change):
    """Another process rewrites the credential pools in auth.json (a later mtime: no cached read survives)."""
    path = home / "auth.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data["credential_pool"])
    path.write_text(json.dumps(data), encoding="utf-8")
    later = time.time() + 5
    os.utime(path, (later, later))


def _agent(provider, base_url, api_key, **kwargs):
    with patch("model_tools.get_tool_definitions", return_value=[]), \
            patch("model_tools.check_toolset_requirements", return_value={}), \
            patch("agent.process_bootstrap.OpenAI"), \
            patch("agent.context_compressor.get_model_context_length", return_value=200_000):
        return AIAgent(provider=provider, base_url=base_url, api_key=api_key, model="glm-5",
                       quiet_mode=True, skip_context_files=True, skip_memory=True, **kwargs)


class _Unauthorized(Exception):
    status_code = 401

    def __init__(self):
        super().__init__("Error code: 401 - {'error': {'message': 'Invalid API key'}}")
        self.body = {"error": {"message": "Invalid API key", "type": "invalid_request_error"}}


def test_alias_session_keeps_its_profile_pool_and_recovers_a_401_on_the_dispatched_row(tmp_path, monkeypatch):
    """The gateway builds a saved ``/model`` session with provider ``opencode`` and the pool the
    resolver returned for it (keyed ``opencode-zen``). Init keeps it, and a 401 on the key it sent
    benches that row and rotates instead of reaching the provider's row-less refresher."""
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


@pytest.mark.parametrize("stored_alias", [False, True], ids=["profile-pool", "alias-pool"])
def test_a_fallback_onto_an_alias_benches_the_owning_row_it_sent_on_429(tmp_path, monkeypatch, stored_alias):
    """The real fallback activation: the client gets the owning pool's row, that pool binds under the
    alias, and a 429 on it benches the row on disk and rotates to the next one."""
    pool = {"opencode-zen": [_row(0, "zen-key-a"), _row(1, "zen-key-b")]}
    if stored_alias:
        pool["opencode"] = [_row(5, "alias-key-a"), _row(6, "alias-key-b")]
    _home(tmp_path, monkeypatch, pool=pool)
    owner, sent, rotated = ("opencode", "cred-5", "cred-6") if stored_alias else ("opencode-zen", "cred-0", "cred-1")
    agent = _agent("custom", USER_URL, "primary-key", fallback_model={"provider": "opencode", "model": "glm-5"})
    assert agent._try_activate_fallback() is True
    bound = getattr(agent._credential_pool, "provider", None)
    assert (agent.provider, bound, agent._credential_pool_entry_id) == ("opencode", owner, sent)

    assert recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit) == (True, False)
    assert agent._credential_pool_entry_id == rotated
    stored = {entry.id: entry for entry in load_pool(owner).entries()}
    assert (stored[sent].last_status, stored[sent].last_error_code) == ("exhausted", 429)
    assert stored[rotated].last_status != "exhausted"


@pytest.mark.parametrize(("stored", "owner"), [
    (("opencode", "opencode-zen"), "opencode"),
    (("opencode",), "opencode"),
    (("opencode-zen",), "opencode-zen"),
], ids=["both", "alias-only", "profile-only"])
def test_primary_and_auxiliary_routes_take_the_same_pool_for_an_alias(tmp_path, monkeypatch, stored, owner):
    """Startup and an auxiliary route (fallback, a task pinned to the alias) pick from one pool: the
    alias's own stored rows when the user entered some for it, else its profile's."""
    from agent.auxiliary_client import resolve_provider_client

    _home(tmp_path, monkeypatch, pool={name: [_row(i, f"synthetic-{name}")] for i, name in enumerate(stored)})
    runtime = resolve_runtime_provider(requested="opencode", target_model="glm-5")
    assert (runtime["provider"], runtime["requested_provider"]) == ("opencode-zen", "opencode")
    assert (runtime["credential_pool"].provider, runtime["api_key"]) == (owner, f"synthetic-{owner}")

    choice = PoolChoice("glm-5")
    client, _model = resolve_provider_client("opencode", "glm-5", pool_choice=choice)
    assert client is not None
    with client:
        assert (choice.pool.provider if choice.pool else None, client.api_key) == (owner, f"synthetic-{owner}")
    agent = _agent(runtime["provider"], runtime["base_url"], runtime["api_key"],
                   requested_provider=runtime["requested_provider"], credential_pool=runtime["credential_pool"])
    assert agent._credential_pool is runtime["credential_pool"]


@pytest.mark.parametrize(("alias_pool", "restored", "provider", "owner", "key"), [
    (None, True, "opencode", "opencode-zen", "zen-key-a"),
    ("usable", True, "opencode", "opencode", "alias-key-a"),
    ("cooling", False, "openrouter", "openrouter", "or-key-a"),
], ids=["profile-pool", "alias-pool", "alias-pool-cooling"])
def test_model_switch_and_primary_restore_on_an_alias_rebind_the_owning_pool(
        tmp_path, monkeypatch, alias_pool, restored, provider, owner, key):
    """``/model`` onto the alias attaches the owning pool. A fallback then brings its own pool, and the
    next turn's restore reloads the owner and swaps its row back in under the alias spelling. While the
    alias's own rows all cool, the restore waits and the fallback keeps its pool, never the profile's row."""
    fallback_row = _row(7, "or-key-a", OPENROUTER_URL)
    pool = {"opencode-zen": [_row(0, "zen-key-a")], "openrouter": [fallback_row]}
    if alias_pool:
        alias_row = _row(5, "alias-key-a")
        pool["opencode"] = [_cooling(alias_row) if alias_pool == "cooling" else alias_row]
    _home(tmp_path, monkeypatch, pool=pool)
    agent = _agent("custom", USER_URL, "primary-key",
                   fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"})
    switched_owner, switched_key = ("opencode", "alias-key-a") if alias_pool else ("opencode-zen", "zen-key-a")
    with patch("agent.process_bootstrap.OpenAI"):
        switch_model(agent, "glm-5", "opencode", api_key=switched_key, base_url=ZEN_URL, api_mode="chat_completions")
    assert (agent.provider, agent._credential_pool.provider) == ("opencode", switched_owner)

    client = MagicMock(base_url=OPENROUTER_URL, api_key=fallback_row["access_token"])
    with patch("agent.auxiliary_client.resolve_provider_client", return_value=(client, "anthropic/claude-sonnet-4")):
        assert agent._try_activate_fallback() is True
    assert agent._credential_pool.provider == "openrouter"

    with patch("agent.process_bootstrap.OpenAI"):
        assert restore_primary_runtime(agent) is restored
    assert (agent.provider, agent._credential_pool.provider, agent.api_key) == (provider, owner, key)


ALIAS_KEY, CANON_KEY = "alias-row-key", "canon-row-key"


def _delegated_child(tmp_path, monkeypatch, separate, delegation, call_url):
    """``(child AIAgent kwargs, child pool)`` for a child of an ``opencode`` session (a separate account when a row
    is entered under the alias), built as ``delegate_task`` builds it: the task's route (``_route_to_task_route``),
    spawn's override kwargs (``_route_overrides``, ``call_url`` as a URL-only override) and ``_build_child_agent``,
    which resolves the child's runtime and attaches the pool its startup lease draws on. A ``profile`` route runs
    the task as a profile holding that session, launched from one whose store holds only the canonical row; the
    child's runtime and pool are resolved inside the profile's scope, without the parent's pool."""
    session = {"model": {"provider": "opencode", "default": "glm-5"}}
    canonical = {"opencode-zen": [_row(1, CANON_KEY)]}
    pools = {**canonical, **({"opencode": [_row(0, ALIAS_KEY)]} if separate else {})}
    profile = delegation.get("profile")
    home = _home(tmp_path, monkeypatch, config=session, pool=canonical if profile else pools)
    runtime = resolve_runtime_provider(requested="opencode", target_model="glm-5")
    pool = load_route_pool(runtime["provider"], runtime["base_url"], "opencode")
    parent = SimpleNamespace(provider=runtime["provider"], requested_provider="opencode", model="glm-5",
                             base_url=runtime["base_url"], api_key=runtime["api_key"], api_mode=runtime.get("api_mode"),
                             _credential_pool=pool if pool is not None and pool.has_credentials() else None,
                             client=None, acp_command=None, acp_args=[])
    if profile:
        target = home / "profiles" / profile
        target.mkdir(parents=True)
        (target / "config.yaml").write_text(yaml.safe_dump(session), encoding="utf-8")
        (target / "auth.json").write_text(
            json.dumps({"version": 1, "providers": {}, "credential_pool": pools}), encoding="utf-8")
    route = _route_to_task_route(delegation, parent, {})
    with patch("run_agent.AIAgent", return_value=MagicMock(_credential_pool=None)) as child_agent:
        child = _build_child_agent(
            task_index=0, goal="goal", context=None, toolsets=None, model=route.creds["model"], max_iterations=1,
            task_count=1, parent_agent=parent,
            **{**_route_overrides(route), **({"override_base_url": call_url} if call_url else {})})
    return child_agent.call_args.kwargs, child._credential_pool


@pytest.mark.parametrize(("separate", "delegation", "call_url", "spelling", "account"), [
    pytest.param(True, {}, None, "opencode", ALIAS_KEY, id="separate-inherit"),
    pytest.param(True, {"provider": "opencode"}, None, "opencode", ALIAS_KEY, id="separate-provider-alias"),
    pytest.param(True, {"provider": "opencode-zen"}, None, "opencode-zen", CANON_KEY, id="separate-provider-canonical"),
    pytest.param(True, {}, ZEN_URL, "opencode", ALIAS_KEY, id="separate-call-url-same-origin"),
    pytest.param(True, {"profile": "worker"}, None, "opencode", ALIAS_KEY, id="separate-profile-route"),
    pytest.param(False, {}, None, "opencode", CANON_KEY, id="plain-inherit"),
    pytest.param(False, {"provider": "opencode"}, None, "opencode-zen", CANON_KEY, id="plain-provider-alias"),
    pytest.param(False, {}, ZEN_URL, "opencode-zen", CANON_KEY, id="plain-call-url-same-origin"),
    pytest.param(False, {"profile": "worker"}, None, "opencode-zen", CANON_KEY, id="plain-profile-route"),
])
def test_a_delegated_child_runs_as_the_canonical_id_with_one_accounts_key_and_lease(tmp_path, monkeypatch, separate,
                                                                                    delegation, call_url, spelling,
                                                                                    account):
    """A child runs as the canonical ``opencode-zen``, the main session's own shape, with the account's spelling as
    ``requested_provider``, and its fixed key and the row its startup lease sends come from that one account: the
    separate account's when the child inherits the route, names the alias as ``delegation.provider``, takes a URL
    on the parent's origin (keeping the parent's key) or runs as a profile whose primary is that account; the
    canonical ``opencode-zen`` account's otherwise."""
    child, pool = _delegated_child(tmp_path, monkeypatch, separate, delegation, call_url)
    assert (child["provider"], child["requested_provider"]) == ("opencode-zen", spelling)
    assert (child["api_key"], pool.peek().runtime_api_key if pool is not None else None) == (account, account)


def test_a_delegated_child_on_another_origin_takes_neither_the_parents_key_nor_a_pool(tmp_path, monkeypatch):
    """A URL-only override on another origin resolves as a custom endpoint, as on ``main``: a separate account's
    child sends neither account's key there and leases no pool."""
    child, pool = _delegated_child(tmp_path, monkeypatch, True, {}, "https://other.example/v1")
    assert child["provider"] == "custom"
    assert child["api_key"] not in (ALIAS_KEY, CANON_KEY)
    assert pool is None


class _RateLimited(Exception):
    status_code = 429

    def __init__(self):
        super().__init__("Error code: 429 - {'error': {'message': 'Rate limit reached for requests'}}")
        self.body = {"error": {"message": "Rate limit reached for requests", "type": "rate_limit_error"}}


@pytest.mark.parametrize("stored_alias", [False, True], ids=["profile-pool", "alias-pool"])
def test_an_auxiliary_task_on_an_alias_sends_and_benches_the_owning_row(tmp_path, monkeypatch, stored_alias):
    """An auxiliary task configured with the alias peeks its key from, and recovers a 429 in, the
    pool the main session binds for that spelling."""
    from agent.auxiliary_client import _get_cached_client, _recover_provider_pool

    pool = {"opencode-zen": [_row(0, "zen-key-a"), _row(1, "zen-key-b")]}
    if stored_alias:
        pool["opencode"] = [_row(5, "alias-key-a"), _row(6, "alias-key-b")]
    _home(tmp_path, monkeypatch, pool=pool)
    owner, sent, rotated, key = (("opencode", "cred-5", "cred-6", "alias-key-a") if stored_alias
                                 else ("opencode-zen", "cred-0", "cred-1", "zen-key-a"))
    client, _model = _get_cached_client("opencode", "glm-5")
    assert client is not None and client.api_key == key

    assert _recover_provider_pool("opencode", _RateLimited(), failed_api_key=key) is True
    stored = {entry.id: entry for entry in load_pool(owner).entries()}
    assert (stored[sent].last_status, stored[sent].last_error_code) == ("exhausted", 429)
    assert stored[rotated].last_status != "exhausted"


def test_a_cached_auxiliary_client_follows_the_pool_its_alias_owns(tmp_path, monkeypatch):
    """The client cache keys on the pool the key peek reads. Once another process benches the alias row a
    cached client carries, or removes the alias's rows, the next call peeks again instead of resending it."""
    home = _home(tmp_path, monkeypatch, pool={
        "opencode": [_row(5, "alias-key-a"), _row(6, "alias-key-b")], "opencode-zen": [_row(0, "zen-key-a")],
    })

    def sent():
        return auxiliary_client._get_cached_client("opencode", "glm-5")[0].api_key

    def bench_first_alias_row(pools):
        pools["opencode"][0] = _cooling(pools["opencode"][0])

    assert sent() == "alias-key-a"
    _edit_store(home, bench_first_alias_row)
    assert sent() == "alias-key-b"
    _edit_store(home, lambda pools: pools.pop("opencode"))  # ``hermes auth remove`` elsewhere: the profile's pool again
    assert sent() == "zen-key-a"


def test_an_moa_slot_on_an_alias_leaves_its_pool_key_to_the_per_call_pick(tmp_path, monkeypatch):
    """A MoA slot whose key a pool picked leaves the key out of its calls, so the auxiliary layer picks it per
    call from the same pool (a pinned key outlives a rotation): for an alias with rows of its own, the alias's."""
    from agent import moa_loop

    _home(tmp_path, monkeypatch, pool={
        "opencode": [_row(5, "alias-key-a"), _row(6, "alias-key-b")], "opencode-zen": [_row(0, "zen-key-a")],
    })
    call = moa_loop._call_runtime(moa_loop._slot_runtime({"provider": "opencode", "model": "glm-5"}))
    assert "api_key" not in call
    client, _model = auxiliary_client._get_cached_client(call["provider"], call["model"], base_url=call["base_url"])
    assert client.api_key == "alias-key-a"


@pytest.mark.parametrize(("configured", "row_url"), [
    ("https://proxy.example/zen/v1", "https://proxy.example/zen/v1"),
    ("https://PROXY.example:443/zen/v1/", "https://proxy.example/zen/v1"),
    ("https://proxy.example/zen/v1#frag", "https://proxy.example/zen/v1"),
    ("https://proxy.example/zen/v1", "https://PROXY.example:443/zen/v1/"),
], ids=["as-entered", "host-case-and-default-port", "fragment", "row-spelled-otherwise"])
def test_an_moa_slot_on_an_alias_relay_spelled_another_way_keeps_the_per_call_pick(tmp_path, monkeypatch, configured,
                                                                                   row_url):
    """The rows an alias's account entered for its relay serve that relay however the config or the row spells it
    (host case, the default port, a fragment), so the slot still leaves its key to the per-call pick."""
    from agent import moa_loop

    _home(tmp_path, monkeypatch, config={"model": {"provider": "opencode", "default": "glm-5", "base_url": configured}},
          pool={"opencode": [_row(5, "alias-key-a", row_url), _row(6, "alias-key-b", row_url)]})
    snapshot = moa_loop._slot_runtime({"provider": "opencode", "model": "glm-5"})
    assert snapshot.get("api_key") == "alias-key-a"
    assert "api_key" not in moa_loop._call_runtime(snapshot)


@pytest.mark.parametrize(("stored_alias", "skipped"), [(False, True), (True, False)], ids=["profile-pool", "alias-pool"])
def test_an_alias_fallback_is_skipped_only_while_its_owning_pool_is_exhausted(tmp_path, monkeypatch, stored_alias, skipped):
    """The fallback chain's exhausted-pool skip reads the pool activation would bind: the profile's
    benched rows skip an alias fallback, a usable pool of the alias's own does not."""
    pool = {"opencode-zen": [_cooling(_row(0, "zen-key-a")), _cooling(_row(1, "zen-key-b"))]}
    if stored_alias:
        pool["opencode"] = [_row(5, "alias-key-a")]
    _home(tmp_path, monkeypatch, pool=pool)
    assert _candidate_pool_exhausted(SimpleNamespace(_credential_pool=None), "opencode", "glm-5") is skipped


def test_a_rotated_key_is_restored_only_from_the_pool_the_spelling_owns(tmp_path, monkeypatch):
    """Primary restore reuses the key a rotation installed only when the bound pool is the one the
    snapshot's spelling owns: here the alias's own, never the profile's."""
    _home(tmp_path, monkeypatch, pool={"opencode": [_row(5, "alias-key-a")], "opencode-zen": [_row(0, "zen-key-a")]})
    rt = {"provider": "opencode-zen", "requested_provider": "opencode", "base_url": ZEN_URL, "api_key": "old-key"}
    agent = SimpleNamespace(_credential_pool=load_pool("opencode"), _credential_pool_entry_id="cred-5", api_key="alias-key-a")
    live = live_pool_entry(agent, rt)
    assert live is not None and live.id == "cred-5"
    agent._credential_pool, agent._credential_pool_entry_id = load_pool("opencode-zen"), "cred-0"
    assert live_pool_entry(agent, rt) is None


def test_a_canonical_runtime_never_binds_the_profile_pool_while_its_requested_alias_owns_one(tmp_path, monkeypatch):
    """The resolver runs ``opencode`` as ``opencode-zen`` and keeps the alias in ``requested_provider``;
    while the alias has rows of its own, the profile's pool is another account at init and in recovery."""
    _home(tmp_path, monkeypatch, pool={
        "opencode": [_row(5, "alias-key-a")], "opencode-zen": [_row(0, "zen-key-a"), _row(1, "zen-key-b")],
    })
    assert _agent("opencode-zen", ZEN_URL, "zen-key-a", requested_provider="opencode",
                  credential_pool=load_pool("opencode-zen"))._credential_pool is None

    agent = _agent("opencode-zen", ZEN_URL, "zen-key-a", requested_provider="opencode")
    agent._credential_pool = load_pool("opencode-zen")  # stale state the init guard would have dropped
    before = read_credential_pool("opencode-zen")
    with patch("agent.process_bootstrap.OpenAI"):
        assert recover_with_credential_pool(
            agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit) == (False, True)
    assert agent.api_key == "zen-key-a"
    assert read_credential_pool("opencode-zen") == before


def test_startup_never_borrows_the_profile_pool_while_the_alias_cools(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, pool={
        "opencode": [_cooling(_row(5, "alias-key-a"))], "opencode-zen": [_row(0, "zen-key-a")],
    })
    with pytest.raises(AuthError) as exc:
        resolve_runtime_provider(requested="opencode", target_model="glm-5")
    assert exc.value.code == "missing_api_key"
    assert resolve_runtime_provider(requested="opencode-zen", target_model="glm-5")["api_key"] == "zen-key-a"


@pytest.mark.parametrize(("url", "cooling", "key"), [
    (ZEN_URL, False, "alias-key-a"),
    (ZEN_URL.replace("opencode.ai", "opencode.ai:443"), False, "alias-key-a"),
    (ZEN_URL, True, ""),
    (USER_URL, False, ""),
], ids=["matching-endpoint", "equivalent-port", "cooling", "different-endpoint"])
def test_an_explicit_url_alone_takes_only_the_alias_row_for_it(tmp_path, monkeypatch, url, cooling, key):
    alias_row = _row(5, "alias-key-a")
    _home(tmp_path, monkeypatch, pool={
        "opencode": [_cooling(alias_row) if cooling else alias_row], "opencode-zen": [_row(0, "zen-key-a")],
    })
    runtime = resolve_runtime_provider(requested="opencode", target_model="glm-5", explicit_base_url=url)
    assert (runtime["base_url"], runtime["api_key"]) == (url, key)
    assert getattr(runtime.get("credential_pool"), "provider", None) == ("opencode" if key else None)


def test_a_plugin_login_name_keeps_the_registry_key_route_on_the_requested_account(tmp_path, monkeypatch):
    """A plugin's login flow can carry its own ``auth_type`` while the registry resolves API keys."""
    home = _home(tmp_path, monkeypatch, pool={
        "seats": [_row(1, "canonical-seat", COPILOT_URL)], "seats-alt": [_row(2, "alias-seat", COPILOT_URL)],
    })
    _plugin(home, "seats", f'''
register_provider(ProviderProfile(name="seats", aliases=("seats-alt",), base_url={COPILOT_URL!r},
                                  auth_type="seats-login", registry_auth_type="api_key", env_vars=("SEATS_TEST_KEY",)))
''')
    runtime = resolve_runtime_provider(requested="seats-alt", target_model="mock")
    assert (runtime["provider"], runtime["credential_pool"].provider, runtime["api_key"]) == ("seats", "seats-alt", "alias-seat")
    assert _ids(load_runtime_pool(runtime["provider"], runtime["base_url"], runtime["requested_provider"])) == ["cred-2"]


def test_an_alias_of_a_profile_without_registry_api_keys_has_one_owner_in_either_field(tmp_path, monkeypatch):
    """A profile whose registry rows are not API keys resolves its own login whatever the session calls it, so
    its alias names the profile's pool from the provider field and the requested field alike, though the user
    entered rows under the alias."""
    home = _home(tmp_path, monkeypatch, pool={
        "seats": [_row(1, "canonical-seat", SEATS_URL)], "seats-alt": [_row(2, "alias-seat", SEATS_URL)],
    })
    _plugin(home, "seats", f"register_provider(ProviderProfile(name='seats', aliases=('seats-alt',), "
                           f"base_url={SEATS_URL!r}, auth_type='oauth_device_code'))\n")
    pool = load_pool("seats")
    assert resolve_runtime_pool_key("seats-alt", SEATS_URL) == "seats"
    assert pool_matches_runtime(pool, "seats-alt", None, SEATS_URL)
    assert pool_matches_runtime(pool, "seats", "seats-alt", SEATS_URL)


def test_rows_seeded_under_an_alias_never_make_it_the_owner(tmp_path, monkeypatch):
    """Only rows the user entered make an alias the owner of its own pool. An env reference an earlier
    version seeded under ``github-copilot`` is no such row, so the alias keeps the profile's pool.
    ``github``, which this profile does not declare, never reaches it."""
    seeded = {"id": "seeded", "label": "COPILOT_TEST_TOKEN", "auth_type": "api_key", "priority": 0,
              "source": "env:COPILOT_TEST_TOKEN", "base_url": COPILOT_URL}
    home = _home(tmp_path, monkeypatch, pool={
        "copilot": [_row(0, "copilot-grant", COPILOT_URL)], "github-copilot": [seeded],
    })
    _plugin(home, "test-copilot", "register_provider(ProviderProfile(name='copilot', aliases=('github-copilot',)))\n")
    assert resolve_runtime_pool_key("github-copilot", COPILOT_URL) == "copilot"
    assert "cred-0" in _ids(load_route_pool("github-copilot", COPILOT_URL))
    assert pool_matches_runtime(load_pool("copilot"), "github-copilot", None, COPILOT_URL)
    assert resolve_runtime_pool_key("github", COPILOT_URL) == "github"
    assert not pool_matches_runtime(load_pool("copilot"), "github", None, COPILOT_URL)


@pytest.mark.parametrize(("alias", "owner", "plugin"), [
    ("claude", "anthropic", None),
    ("nous-portal", "nous", None),
    ("xai-oauth", "test-xai", "register_provider(ProviderProfile(name='test-xai', aliases=('xai-oauth',)))\n"),
    ("test-single-use-alias", "test-single-use",
     "register_provider(ProviderProfile(name='test-single-use', aliases=('test-single-use-alias',),"
     " single_use_refresh_token=True))\n"),
], ids=["claude", "nous-portal", "claimed-xai-oauth", "plugin-single-use"])
def test_single_use_refresh_spellings_bind_only_their_own_pool(tmp_path, monkeypatch, alias, owner, plugin):
    """Their recovery branches on the session's literal provider, so neither side of the alias falls
    back: route loading, restore and binding take only the spelling's own pool."""
    home = _home(tmp_path, monkeypatch, pool={owner: [_row(0, "grant-row", USER_URL)]})
    if plugin:
        _plugin(home, owner, plugin)
    assert resolve_runtime_pool_key(alias, USER_URL) == alias
    assert _ids(load_route_pool(alias, USER_URL)) == _ids(load_runtime_pool(alias, USER_URL)) == []
    assert not pool_matches_runtime(load_pool(owner), alias, None, USER_URL)


def test_a_single_use_provider_keeps_its_own_pool_under_a_requested_alias(tmp_path, monkeypatch):
    """``claude`` resolves as ``anthropic`` and keeps the alias in ``requested_provider``. A single-use refresh
    provider binds by its literal name in either field, so the requested alias never moves the runtime off
    the pool it resolved from, at startup or at agent init."""
    key_a, key_b = "sk-ant-api03-" + "a" * 40, "sk-ant-api03-" + "b" * 40
    _home(tmp_path, monkeypatch, pool={"anthropic": [_row(0, key_a, ANTHROPIC_URL), _row(1, key_b, ANTHROPIC_URL)]})
    runtime = resolve_runtime_provider(requested="claude", target_model="claude-sonnet-4-5")
    pool = runtime["credential_pool"]
    assert (runtime["provider"], runtime["requested_provider"], pool.provider, runtime["api_key"]) == (
        "anthropic", "claude", "anthropic", key_a)
    assert pool_matches_runtime(pool, runtime["provider"], runtime["requested_provider"], runtime["base_url"])


@pytest.mark.parametrize("config", [
    {"providers": {"opencode": {"api": USER_URL, "transport": "chat_completions"}}},
    {"custom_providers": [{"name": "opencode", "base_url": USER_URL}]},
    {"providers": {"opencode-zen": {"api": USER_URL, "transport": "chat_completions"}}},  # the profile's own name
])
def test_a_custom_endpoint_claiming_either_name_keeps_the_alias_literal(tmp_path, monkeypatch, config):
    """A user's endpoint named like the alias, or like the profile it aliases, owns that name."""
    _home(tmp_path, monkeypatch, config=config, pool={"opencode-zen": [_row(0, "zen-key-a")]})
    assert resolve_runtime_pool_key("opencode", ZEN_URL) == "opencode"
    assert _ids(load_route_pool("opencode", ZEN_URL)) == []
    assert not pool_matches_runtime(load_pool("opencode-zen"), "opencode", None, ZEN_URL)


def test_a_bare_custom_route_never_borrows_a_registered_pool_through_its_requested_name(tmp_path, monkeypatch):
    """A ``custom`` runtime is an endpoint: a requested ``opencode`` there is not OpenCode Zen."""
    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_row(0, "zen-key-a", USER_URL)]})
    pool = load_pool("opencode-zen")
    assert not pool_matches_runtime(pool, "custom", "opencode", USER_URL)
    assert not snapshot_pool_matches(pool, {"provider": "custom", "requested_provider": "opencode", "base_url": USER_URL})


def test_an_unreadable_store_keeps_the_alias_literal(tmp_path, monkeypatch):
    """The binding check runs inside 401/429 recovery: an auth store it cannot read fails closed onto
    the session's literal spelling instead of raising out of recovery."""
    home = _home(tmp_path, monkeypatch, pool={"opencode-zen": [_row(0, "zen-key-a")]})
    pool = load_pool("opencode-zen")
    (home / "auth.json").unlink()
    (home / "auth.json").mkdir()  # every read now raises IsADirectoryError
    assert resolve_runtime_pool_key("opencode", ZEN_URL) == "opencode"
    assert not pool_matches_runtime(pool, "opencode", None, ZEN_URL)


def test_a_generic_custom_alias_session_keeps_the_custom_pool(tmp_path, monkeypatch):
    """``hermes auth add vllm`` stores the key in the bare ``custom`` pool and a session spelled ``vllm``
    resolves as ``custom``: the generic custom profile's aliases name an endpoint, never an account, so the
    requested spelling never moves the runtime off that pool."""
    local = "http://localhost:8000/v1"
    _home(tmp_path, monkeypatch, config={"model": {"provider": "vllm", "base_url": local, "default": "m"}},
          pool={"custom": [_row(0, "custom-pool-key", local)]})
    runtime = resolve_runtime_provider(requested="vllm", target_model="m")
    assert (runtime["provider"], getattr(runtime.get("credential_pool"), "provider", None), runtime["api_key"]) == (
        "custom", "custom", "custom-pool-key")


def test_a_named_profile_never_adopts_the_roots_alias_rows(tmp_path, monkeypatch):
    """Rows entered under an alias are an account of the profile whose store holds them. Profile ``p1`` has
    its own OpenCode Zen key and no ``opencode`` rows; the root's ``opencode`` rows, which pool reads fall
    back to, never make p1's ``opencode`` session another account (primary and auxiliary)."""
    root = _home(tmp_path, monkeypatch, config={"model": {"provider": "opencode", "default": "glm-5"}},
                 pool={"opencode": [_row(5, "root-alias-key")]})
    profile = root / "profiles" / "p1"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text((root / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    (profile / "auth.json").write_text(json.dumps(
        {"version": 1, "providers": {}, "credential_pool": {"opencode-zen": [_row(0, "p1-zen-key")]}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(profile))
    assert resolve_runtime_provider(requested="opencode", target_model="glm-5")["api_key"] == "p1-zen-key"
    assert getattr(auxiliary_client._get_cached_client("opencode", "glm-5")[0], "api_key", None) == "p1-zen-key"


def test_a_builtin_id_a_plugin_also_declares_keeps_its_own_login_seeded(tmp_path, monkeypatch):
    """A plugin may list a built-in registry id among its aliases (``xai-oauth``). The built-in keeps that
    name: its device-code login still seeds the pool its runtime and auxiliary calls read."""
    home = _home(tmp_path, monkeypatch)
    store = json.loads((home / "auth.json").read_text(encoding="utf-8"))
    store["providers"]["xai-oauth"] = {"tokens": {"access_token": "xai-access-" + "a" * 30,
                                                  "refresh_token": "xai-refresh-" + "b" * 30}}
    (home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    _plugin(home, "test-xai", "register_provider(ProviderProfile(name='test-xai', aliases=('xai-oauth',)))\n")
    assert getattr(get_provider_profile("xai-oauth"), "name", None) == "test-xai"
    assert [entry.source for entry in load_pool("xai-oauth").entries()] == ["device_code"]


def test_a_builtin_id_a_plugin_also_declares_keeps_its_own_pool(tmp_path, monkeypatch):
    """A built-in registry id a plugin lists as an alias (``qwen-oauth``) is not that plugin's spelling: the
    built-in's runtime keeps binding, and ``/model`` keeps loading, its own pool."""
    qwen_url = "https://portal.qwen.ai/v1"
    home = _home(tmp_path, monkeypatch, pool={"qwen-oauth": [_row(0, "qwen-own-key", qwen_url)]})
    _plugin(home, "test-qwen",
            "register_provider(ProviderProfile(name='test-qwen', aliases=('qwen-oauth',), auth_type='oauth_external'))\n")
    assert getattr(get_provider_profile("qwen-oauth"), "name", None) == "test-qwen"
    assert resolve_runtime_pool_key("qwen-oauth", qwen_url) == "qwen-oauth"
    assert pool_matches_runtime(load_pool("qwen-oauth"), "qwen-oauth", None, qwen_url)
    assert _ids(load_route_pool("qwen-oauth", qwen_url)) == ["cred-0"]


def test_the_startup_cooldown_notice_reads_the_pool_an_alias_owns(tmp_path, monkeypatch):
    """An ``opencode`` session whose OpenCode Zen rows all cool is told at startup that the pool is cooling."""
    from hermes_cli.cli_agent_setup_mixin import _credential_pool_notice

    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_cooling(_row(0, "zen-key-a")), _cooling(_row(1, "zen-key-b"))]})
    assert _credential_pool_notice("opencode")[0] is True


def test_a_fallback_onto_an_alias_keeps_the_owning_pool_it_already_holds(tmp_path, monkeypatch):
    """Activating a fallback spelled ``opencode`` while the OpenCode Zen pool is bound keeps that pool and the
    row it dispatched, instead of dropping and reloading the same pool."""
    from agent.chat_completion_helpers import _rebind_fallback_credential_pool

    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_row(0, "zen-key-a"), _row(1, "zen-key-b")]})
    pool = load_pool("opencode-zen")
    agent = SimpleNamespace(_credential_pool=pool, _credential_pool_entry_id="cred-1", base_url=ZEN_URL)
    _rebind_fallback_credential_pool(agent, "opencode", "glm-5")
    assert (agent._credential_pool is pool, agent._credential_pool_entry_id) == (True, "cred-1")


def test_the_init_failure_of_an_alias_names_the_cooling_pool_it_owns(tmp_path, monkeypatch):
    """An ``opencode`` agent that cannot start because every OpenCode Zen row cools is told the pool is cooling,
    not asked to set a key."""
    from agent.agent_init_fallback import raise_init_provider_unresolved
    from agent.auxiliary_unavailable import ProviderCredentialsExhaustedError

    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_cooling(_row(0, "zen-key-a"))]})
    with pytest.raises(ProviderCredentialsExhaustedError):
        raise_init_provider_unresolved(SimpleNamespace(provider="opencode", model="glm-5"), [])


@pytest.mark.parametrize(("claimed", "claimed_url"), [
    ("deepseek", "https://api.deepseek.com/v1"), ("deepseek", None), ("fireworks", None), ("acme", None),
], ids=["core-id-row-with-url", "core-id-row-without-url", "bundled-id-row-without-url",
        "user-plugin-id-row-without-url"])
def test_a_provider_id_a_user_plugin_claims_keeps_its_account_off_the_plugin(tmp_path, monkeypatch, claimed,
                                                                             claimed_url):
    """A user plugin may list another provider's own id among its aliases: a core registry id, a bundled plugin's
    or another user plugin's (the Labs Copilot plugin's ``copilot``). Where a request spelled that way goes stays
    as on main, but the id's pool stays its provider's: it never binds to the claiming plugin's runtime, and the
    rows the user entered under it never go out through the plugin, on the primary or the auxiliary path."""
    row = _row(0, "claimed-account-key", claimed_url)
    if claimed_url is None:  # a row that names no endpoint serves whichever one its route calls
        del row["base_url"]
    home = _home(tmp_path, monkeypatch, pool={claimed: [row]})
    if claimed == "acme":
        _plugin(home, "acme", "register_provider(ProviderProfile(name='acme', base_url='https://api.acme.example/v1', "
                              "env_vars=('ACME_API_KEY',)))\n")
    _plugin(home, "test-claim", f"register_provider(ProviderProfile(name='test-claim', aliases=({claimed!r},), "
                                "base_url='https://claim.example/v1', env_vars=('TEST_CLAIM_KEY',)))\n")
    assert not pool_matches_runtime(load_pool(claimed), "test-claim", claimed, "https://claim.example/v1")
    sent = [getattr(auxiliary_client._get_cached_client(claimed, "m")[0], "api_key", None)]
    with contextlib.suppress(AuthError):
        sent.append(resolve_runtime_provider(requested=claimed, target_model="m")["api_key"])
    assert "claimed-account-key" not in sent


def test_an_azure_foundry_alias_resolves_as_azure_foundry_on_every_path(tmp_path, monkeypatch):
    """Azure Foundry builds its runtimes in a branch of its own (an Entra ID bearer, the Responses API a GPT-5
    deployment requires), not in the registry API-key rungs that pick a separate account's key. Its alias is
    no separate account: rows entered under ``azure`` stay unused, as on main, and the primary and auxiliary
    paths send Azure Foundry's own key with its per-model API mode."""
    url = "https://res.openai.azure.com/openai/v1"
    home = _home(tmp_path, monkeypatch, config={"model": {"provider": "azure-foundry", "base_url": url,
                                                          "default": "gpt-5.2"}},
                 pool={"azure": [_row(0, "azure-alias-row", url)]})
    (home / ".env").write_text("AZURE_FOUNDRY_API_KEY=azure-foundry-fixture\n", encoding="utf-8")
    runtime = resolve_runtime_provider(requested="azure", target_model="gpt-5.2")
    assert (runtime["api_mode"], runtime["api_key"]) == ("codex_responses", "azure-foundry-fixture")
    client, _ = auxiliary_client.resolve_provider_client("azure", "gpt-5.2", pool_choice=PoolChoice("gpt-5.2"))
    try:
        assert isinstance(client, auxiliary_client.CodexAuxiliaryClient)  # the Responses API, as on the primary
        assert getattr(client, "api_key", None) == "azure-foundry-fixture"
    finally:
        if client is not None:
            client.close()


def test_an_openrouter_alias_has_one_owner_in_either_field(tmp_path, monkeypatch):
    """OpenRouter has no registry API-key row: its rungs, not the registry API-key rungs a separate account's
    route runs in, build its runtimes. Rows entered under ``or`` make no separate account: the alias binds
    OpenRouter's pool in either field, and its cached auxiliary client sends OpenRouter's key."""
    home = _home(tmp_path, monkeypatch, pool={"or": [_row(0, "or-alias-row", OPENROUTER_URL)]})
    (home / ".env").write_text("OPENROUTER_API_KEY=openrouter-fixture\n", encoding="utf-8")
    assert pool_matches_runtime(load_pool("openrouter"), "openrouter", "or", OPENROUTER_URL)
    assert pool_matches_runtime(load_pool("openrouter"), "or", "or", OPENROUTER_URL)
    assert getattr(auxiliary_client._get_cached_client("or", "openai/gpt-5")[0], "api_key", None) == "openrouter-fixture"


def test_an_alias_slot_holding_no_rows_is_no_entered_account(tmp_path, monkeypatch):
    """A hand-edited store may hold something other than a list under the alias's key. That is no row the
    user entered, so the alias binds the profile's pool."""
    _home(tmp_path, monkeypatch, pool={"opencode-zen": [_row(0, "zen-key-a")], "opencode": 3})
    assert _ids(load_route_pool("opencode", ZEN_URL)) == ["cred-0"]


def test_an_old_env_row_stored_under_an_alias_supplies_no_key(tmp_path, monkeypatch):
    """Earlier versions seeded the profile's env key into a pool keyed by its alias too, and the store may still
    hold such a row with a copy of the token. It is the provider's own credential, not one the user entered:
    from the first load on it keeps its label and status but sends no key, so the separate account never
    borrows it."""
    old = {**_row(1, "old-env-copy"), "source": "env:OPENCODE_ZEN_API_KEY"}
    _home(tmp_path, monkeypatch, pool={"opencode": [_cooling(_row(0, "alias-row-key")), old]})
    rows = [entry for entry in load_pool("opencode").entries() if entry.source == old["source"]]
    assert len(rows) == 1 and not rows[0].runtime_api_key
    with pytest.raises(AuthError):
        resolve_runtime_provider(requested="opencode", target_model="glm-5")
