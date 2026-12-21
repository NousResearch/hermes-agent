"""#154360 part A: an auxiliary client sends a hooked pool row's key only through the producer.

Auxiliary tasks, the aux discovery chain, a fallback or voice bind (``PoolChoice``), the plugin-OAuth
aux client and the setup flow take a hooked row's key only as the producer derives it, and only to
where its route goes. A refusal builds no client and sends nothing in its place: neither the stored
grant nor an ambient key, nor the provider's own key; an alias holding another account in its own
pool keeps its own answer where none of its rows serves or the serving row's string hook returns no
key, and any other refusal of its serving row sends nothing. Nothing between the auxiliary layer and
the client is mocked: every client it builds is recorded. Real auth store in the test HERMES_HOME,
fake secrets only. New SDK names are imported inside fixtures and tests, so a missing one fails per
test.
"""

from __future__ import annotations

import importlib
from typing import Any

import pytest

import providers
from agent import auxiliary_client
from agent.credential_pool import PooledCredential, load_pool, write_credential_pool
from hermes_cli import runtime_provider as rp
from hermes_cli.auth import PROVIDER_REGISTRY, AuthError, ProviderConfig
from providers.base import ProviderProfile
from tests.agent.test_pool_route_runtime import (
    BEARER, GRANT, OPERATOR, PROVIDER, SOURCE, TARGET, _exchanging, _home, _row, _saved, _use)

OTHER = "https://api.eu.example"  # a second account endpoint of a mixed-endpoint pool (#68237)
ALIAS = "pairalias"  # a declared alias of PROVIDER holding another account in its own pool (#160726)
SAVED_KEY = "fake-alias-saved-key"
OWNS_SECRET = pytest.mark.parametrize("owns_secret", [False, True], ids=["generic-rung", "own-resolver"])


@pytest.fixture(autouse=True)
def _isolated_caches():
    auxiliary_client._client_cache.clear()
    try:
        from agent.credential_pool import runtime
    except ImportError:
        runtime = None
    before = set(runtime._HELD) if runtime is not None else set()
    yield
    auxiliary_client._client_cache.clear()
    if runtime is not None:
        with runtime._LOCK:
            for key in set(runtime._HELD) - before:
                runtime._HELD.pop(key, None)


@pytest.fixture
def built(monkeypatch):
    """Every client the auxiliary layer builds, as (key, URL): the OpenAI constructor and the profile's."""
    calls = []

    def record(**kwargs):
        calls.append((kwargs.get("api_key"), str(kwargs.get("base_url") or "").rstrip("/")))
        return type("Client", (), {"api_key": kwargs.get("api_key"), "base_url": kwargs.get("base_url")})()

    monkeypatch.setattr(auxiliary_client, "_create_openai_client", record)
    return calls, record


def _pool_sends(calls):
    """The recorded clients that carry a pool row's key (the grant or the derived key), wherever they go."""
    return [call for call in calls if call[0] in (GRANT, BEARER)]


def _hooked(tmp_path, monkeypatch, record, auth_type="api_key", hook="typed", fail=False, declines=False,
            owns_secret=False, **config):
    """PROVIDER as ``auth_type`` whose clients are recorded, with one saved row. ``hook``: a typed pair
    (BEARER at TARGET) or a historical string hook that exchanges its row and moves it to TARGET; it
    raises with ``fail`` and returns no key with ``declines``; ``owns_secret``: the provider resolves its
    own secret too (resolve_api_key_secret)."""
    declared: dict[str, Any] = {}
    if hook == "typed":
        from providers.base import PoolRuntimeCredential

        declared = {"credential_pool_base_urls": (SOURCE, TARGET)}

    class Hooked(ProviderProfile):
        def prepare_pool_entry(self, entry, api_key) -> Any:  # a declining hook returns no key at all
            if fail:
                raise RuntimeError("fake exchange failure")
            if declines:
                return None if hook == "typed" else ""
            if hook == "typed":
                return PoolRuntimeCredential(BEARER, TARGET)
            if api_key == GRANT:
                entry.access_token, entry.base_url = BEARER, TARGET
            return BEARER

        def create_client(self, **kwargs):
            return record(**kwargs)

    if owns_secret:
        Hooked.resolve_api_key_secret = lambda self: ("fake-provider-key", "plugin")
    _home(tmp_path, monkeypatch, **config)
    monkeypatch.setitem(PROVIDER_REGISTRY, PROVIDER, ProviderConfig(PROVIDER, PROVIDER, auth_type, inference_base_url=SOURCE))
    profile = Hooked(name=PROVIDER, base_url=SOURCE, default_aux_model="fixture-model", **declared)
    _use(monkeypatch, profile)
    _saved(_row())
    return profile


@OWNS_SECRET
@pytest.mark.parametrize("auth_type", ["api_key", "oauth_external"])
@pytest.mark.parametrize("aux_url", [None, SOURCE, OPERATOR], ids=["provider-default", "declared-sibling", "relay"])
def test_an_auxiliary_client_sends_the_derived_key_only_where_its_route_goes(tmp_path, monkeypatch, built, auth_type, aux_url,
                                                                             owns_secret):
    """auxiliary.<task>.base_url: the derived key goes to its route's endpoint, else no client is built: neither
    the derived key nor the stored grant nor the provider's own key goes in its place."""
    calls, record = built
    _hooked(tmp_path, monkeypatch, record, auth_type, owns_secret=owns_secret)
    client, _model = auxiliary_client._get_cached_client(PROVIDER, "fixture-model", base_url=aux_url)
    assert calls == ([(BEARER, TARGET)] if aux_url is None else []), calls
    assert (client is None) is (aux_url is not None)


def test_an_auxiliary_client_with_active_main_runtime_still_refuses_a_relay(tmp_path, monkeypatch, built):
    """When main_runtime matches a hooked provider's row, the auxiliary client still validates the route
    through pool_send instead of bypassing it onto an operator relay."""
    calls, record = built
    _hooked(tmp_path, monkeypatch, record)
    main_rt = rp.resolve_runtime_provider(requested=PROVIDER, target_model="fixture-model")
    assert main_rt["api_key"] == BEARER
    client, _model = auxiliary_client._get_cached_client(PROVIDER, "fixture-model", base_url=OPERATOR, main_runtime=main_rt)
    assert (client, calls) == (None, [])


def test_an_auxiliary_client_never_goes_around_a_model_base_url_relay(tmp_path, monkeypatch, built):
    """model.base_url names an operator relay outside the origins: the main runtime refuses, and so does aux."""
    calls, record = built
    _hooked(tmp_path, monkeypatch, record)
    model = {"provider": PROVIDER, "default": "fixture-model", "base_url": OPERATOR}
    monkeypatch.setattr(rp, "_get_model_config", lambda: dict(model))
    with pytest.raises(AuthError, match="not admitted"):
        rp.resolve_runtime_provider(requested=PROVIDER, target_model="fixture-model")
    assert (auxiliary_client._get_cached_client(PROVIDER, "fixture-model")[0], calls) == (None, [])


@OWNS_SECRET
@pytest.mark.parametrize("auth_type", ["api_key", "oauth_external"])
@pytest.mark.parametrize("hook, outcome", [("typed", "raises"), ("typed", "declines"), ("string", "raises")])
def test_a_hook_that_fails_or_declines_sends_nothing_from_an_auxiliary_client(tmp_path, monkeypatch, built, auth_type,
                                                                            hook, outcome, owns_secret):
    """No client is built: neither the stored grant nor an ambient key nor the provider's own key goes in
    the derived key's place. A string hook that returns no key leaves the request to the generic API-key
    lookup, as before (pinned in test_pool_route_runtime)."""
    calls, record = built
    _hooked(tmp_path, monkeypatch, record, auth_type, hook, fail=outcome == "raises", declines=outcome == "declines",
            owns_secret=owns_secret)
    assert (auxiliary_client._get_cached_client(PROVIDER, "fixture-model")[0], calls) == (None, [])


@pytest.mark.parametrize("case", ["hook-error", "model-relay"])
def test_a_refusal_in_the_aux_discovery_chain_never_reaches_the_generic_rung(tmp_path, monkeypatch, built, case):
    """The aux discovery chain (no task provider configured) skips a hooked row the producer refuses:
    it sends no pool key anywhere and never asks the generic API-key lookup for the stored grant."""
    from hermes_cli import auth

    calls, record = built
    _hooked(tmp_path, monkeypatch, record, "api_key", fail=case == "hook-error")
    if case == "model-relay":
        model = {"provider": PROVIDER, "default": "fixture-model", "base_url": OPERATOR}
        monkeypatch.setattr(rp, "_get_model_config", lambda: dict(model))
    rung, real = [], auth._resolve_api_key_provider_secret
    monkeypatch.setattr(auth, "_resolve_api_key_provider_secret",
                        lambda provider_id, pconfig: rung.append(provider_id) or real(provider_id, pconfig))
    auxiliary_client._resolve_api_key_provider()
    assert (_pool_sends(calls), [p for p in rung if p == PROVIDER]) == ([], [])


def test_a_typed_refusal_never_reaches_the_generic_api_key_rung(tmp_path, monkeypatch, built):
    """The refused derived key is not replaced by the row's stored grant, which hermes_cli.auth's API-key
    rung would read from the auth store."""
    from hermes_cli import auth

    calls, record = built
    _hooked(tmp_path, monkeypatch, record)
    rung, real = [], auth._resolve_api_key_provider_secret
    monkeypatch.setattr(auth, "_resolve_api_key_provider_secret",
                        lambda provider_id, pconfig: rung.append(provider_id) or real(provider_id, pconfig))
    client, _model = auxiliary_client._get_cached_client(PROVIDER, "fixture-model", base_url=OPERATOR)
    assert (client, calls, [p for p in rung if p == PROVIDER]) == (None, [], [])


@pytest.mark.parametrize("entry_url", [None, OPERATOR], ids=["no-url", "relay-url"])
def test_a_fallback_bind_takes_the_derived_key_only_with_its_route(tmp_path, monkeypatch, built, entry_url):
    """route_binding's fallback or voice bind (PoolChoice -> registry_route_key) in a process holding no
    route: the derived key at its route's endpoint; at a fallback entry's relay URL, nothing."""
    calls, record = built
    _hooked(tmp_path, monkeypatch, record)
    choice = rp.PoolChoice("fixture-model")
    auxiliary_client.resolve_provider_client(PROVIDER, "fixture-model", explicit_base_url=entry_url, pool_choice=choice)
    assert calls == ([(BEARER, TARGET)] if entry_url is None else []), calls
    assert (choice.picked is not None) is (entry_url is None)


@pytest.mark.parametrize("hook", ["typed", "string"])
def test_a_bind_to_one_endpoint_of_a_mixed_pool_takes_the_row_serving_it(tmp_path, monkeypatch, hook):
    """A fallback or voice bind at OTHER (PoolChoice -> registry_route_key) picks among the rows serving
    OTHER, as for a provider without a hook (#68237): the eu row's key goes there, not the first row's."""
    declared: dict[str, Any] = {}
    if hook == "typed":
        from providers.base import PoolRuntimeCredential

        declared = {"credential_pool_base_urls": (SOURCE, OTHER)}

    class Mixed(ProviderProfile):
        def prepare_pool_entry(self, entry, api_key) -> Any:  # each row keeps its own endpoint
            key = "fake-exchanged-" + api_key
            return PoolRuntimeCredential(key) if hook == "typed" else key

    _home(tmp_path, monkeypatch)
    _use(monkeypatch, Mixed(name=PROVIDER, base_url=SOURCE, **declared))
    _saved(_row("us", access_token="fake-grant-us"), _row("eu", access_token="fake-grant-eu", base_url=OTHER, priority=1))
    sent = rp.registry_route_key(PROVIDER, PROVIDER, PROVIDER_REGISTRY[PROVIDER], lambda _p: {"api_key": "", "base_url": ""},
                                 rp.PoolChoice("fixture-model"), model="fixture-model", base_url=OTHER)
    assert sent == ("fake-exchanged-fake-grant-eu", OTHER)


@OWNS_SECRET
def test_a_bind_to_an_endpoint_no_row_serves_never_sends_a_stored_secret(tmp_path, monkeypatch, owns_secret):
    """A fallback or voice bind (PoolChoice -> registry_route_key) of a string-hooked provider to an endpoint
    none of its rows in rotation serves sends nothing, where the generic API-key lookup used to send a row's
    stored secret. A provider that resolves its own key (resolve_api_key_secret) sends it there, as before."""
    from hermes_cli.auth import resolve_api_key_provider_credentials

    _home(tmp_path, monkeypatch)
    _exchanging(monkeypatch, owns_secret=owns_secret)
    _saved(_row())  # its one row serves SOURCE
    sent = rp.registry_route_key(PROVIDER, PROVIDER, PROVIDER_REGISTRY[PROVIDER], resolve_api_key_provider_credentials,
                                 rp.PoolChoice("fixture-model"), model="fixture-model", base_url=OTHER)
    assert sent == ("fake-provider-key" if owns_secret else "", OTHER)


@OWNS_SECRET
def test_a_bind_whose_serving_rows_string_hook_returns_no_key_sends_nothing(tmp_path, monkeypatch, owns_secret):
    """A fallback or voice bind to the endpoint the row serves, whose string hook returns no key there:
    nothing is sent, where the generic API-key lookup used to send the row's stored grant. A provider
    that resolves its own key sends it there, as before."""
    from hermes_cli.auth import resolve_api_key_provider_credentials

    _home(tmp_path, monkeypatch)
    _exchanging(monkeypatch, declines=True, owns_secret=owns_secret)
    _saved(_row())  # its one row serves SOURCE
    sent = rp.registry_route_key(PROVIDER, PROVIDER, PROVIDER_REGISTRY[PROVIDER], resolve_api_key_provider_credentials,
                                 rp.PoolChoice("fixture-model"), model="fixture-model", base_url=SOURCE)
    assert sent == ("fake-provider-key" if owns_secret else "", SOURCE)


def test_a_string_hooked_row_without_base_url_keeps_the_provider_default_endpoint(tmp_path, monkeypatch, built):
    """A guard that passes on the base commit too: a non-separate string-hooked row with no stored
    base_url and no caller base_url still resolves the provider's default endpoint in registry_route_key
    and auxiliary_client.resolve_provider_client."""
    from hermes_cli.auth import resolve_api_key_provider_credentials

    calls, _record = built
    _home(tmp_path, monkeypatch)
    _exchanging(monkeypatch)
    _saved(_row(base_url=None))
    sent = rp.registry_route_key(PROVIDER, PROVIDER, PROVIDER_REGISTRY[PROVIDER], resolve_api_key_provider_credentials,
                                 rp.PoolChoice("fixture-model"), model="fixture-model", base_url=None)
    assert sent == (BEARER, SOURCE)
    client, _model = auxiliary_client.resolve_provider_client(
        PROVIDER, "fixture-model", pool_choice=rp.PoolChoice("fixture-model"))
    assert client is not None and calls == [(BEARER, SOURCE)]
    plain, _model = auxiliary_client.resolve_provider_client(PROVIDER, "fixture-model")
    assert plain is not None and calls[-1][1] == SOURCE


def test_a_declining_string_hook_without_an_explicit_endpoint_keeps_the_generic_lookup(tmp_path, monkeypatch):
    """A guard that passes on the base commit too: without an explicit base_url, a declining string hook
    falls through to the generic lookup instead of retrying the pool pick against the default endpoint."""
    from hermes_cli.auth import resolve_api_key_provider_credentials

    _home(tmp_path, monkeypatch)
    _exchanging(monkeypatch, declines=True)
    _saved(_row())
    sent = rp.registry_route_key(PROVIDER, PROVIDER, PROVIDER_REGISTRY[PROVIDER], resolve_api_key_provider_credentials,
                                 rp.PoolChoice("fixture-model"), model="fixture-model", base_url=None)
    assert sent == (GRANT, SOURCE)


def _alias_account(tmp_path, monkeypatch, hook, row_url):
    """PROVIDER with an alias holding another account in its own pool (#160726): one row the user entered,
    at ``row_url``, and the account's saved key SAVED_KEY; the alias route's endpoint is SOURCE. ``hook``,
    string or typed (typed lists SOURCE and OTHER): ``-own`` also resolves the provider's own key,
    ``-declines`` returns no key, ``-raises`` raises; else it exchanges the row's grant."""
    typed = hook.startswith("typed")
    declared: dict[str, Any] = {"credential_pool_base_urls": (SOURCE, OTHER)} if typed else {}

    class Separate(ProviderProfile):
        def prepare_pool_entry(self, entry, api_key) -> Any:
            if hook.endswith("raises"):
                raise RuntimeError("fake exchange failure")
            if hook.endswith("declines"):
                return None if typed else ""
            if not typed:
                return "fake-exchanged-" + api_key
            from providers.base import PoolRuntimeCredential
            return PoolRuntimeCredential("fake-derived-" + api_key)

    if "-own" in hook:
        Separate.resolve_api_key_secret = lambda self: ("fake-provider-key", "plugin")
    _home(tmp_path, monkeypatch)
    monkeypatch.setenv("PAIRPROV_FIXTURE_KEY", SAVED_KEY)
    pconfig = ProviderConfig(PROVIDER, PROVIDER, "api_key", inference_base_url=SOURCE, api_key_env_vars=("PAIRPROV_FIXTURE_KEY",))
    monkeypatch.setitem(PROVIDER_REGISTRY, PROVIDER, pconfig)
    profile = Separate(name=PROVIDER, base_url=SOURCE, aliases=(ALIAS,), **declared)
    lookup = providers.get_provider_profile
    for module in (providers, importlib.import_module("agent.credential_pool.providers")):  # as a plugin registers it
        monkeypatch.setattr(module, "get_provider_profile", lambda name: profile if name in (PROVIDER, ALIAS) else lookup(name))
    write_credential_pool(ALIAS, [PooledCredential(provider=ALIAS, id="a1", label="a1", priority=0, source="manual",
                                                   auth_type="api_key", access_token="fake-alias-grant", base_url=row_url).to_dict()])


def _alias_bind():
    """What a fallback or voice bind of the alias (PoolChoice -> registry_route_key) sends: (key, URL)."""
    from hermes_cli.auth import resolve_api_key_provider_credentials

    return rp.registry_route_key(PROVIDER, ALIAS, PROVIDER_REGISTRY[PROVIDER], resolve_api_key_provider_credentials,
                                 rp.PoolChoice("fixture-model"), model="fixture-model")


def _alias_main():
    """What the alias's main session sends: (key, URL)."""
    runtime = rp.resolve_runtime_provider(requested=ALIAS, target_model="fixture-model")
    return runtime["api_key"], runtime["base_url"]


@pytest.mark.parametrize("hook", ["string", "string-own", "typed"])
def test_a_separate_account_none_of_whose_rows_serves_its_endpoint_sends_its_saved_key(tmp_path, monkeypatch, hook):
    """An alias holding another account in its own pool, whose one row serves only OTHER, at its route's
    endpoint: the bind and the main runtime send that account's saved key there, the alias route's own
    answer, as before. It is no pool row's secret. The string cases pass on the base commit as guards."""
    _alias_account(tmp_path, monkeypatch, hook, row_url=OTHER)
    assert (_alias_bind(), _alias_main()) == ((SAVED_KEY, SOURCE), (SAVED_KEY, SOURCE))


@pytest.mark.parametrize("hook", ["string-declines", "string-own-declines"])
def test_a_separate_accounts_serving_row_whose_string_hook_returns_no_key_sends_its_saved_key(tmp_path, monkeypatch, hook):
    """The alias account's row serves its route's endpoint, but the provider's string hook returns no key
    there: the bind and the main runtime send that account's saved key, as before, also when the provider
    resolves its own key (never asked for an alias). Guards that pass on the base commit."""
    _alias_account(tmp_path, monkeypatch, hook, row_url=SOURCE)
    assert (_alias_bind(), _alias_main()) == ((SAVED_KEY, SOURCE), (SAVED_KEY, SOURCE))


@pytest.mark.parametrize("explicit_url", [None, SOURCE], ids=["default", "explicit-base-url"])
def test_a_separate_accounts_serving_row_carries_its_derived_route_on_main_and_explicit_base_url(
        tmp_path, monkeypatch, explicit_url):
    """A separate alias account's serving row returning a typed credential carries credential_route on
    both the main runtime and an explicit --base-url without --api-key."""
    _alias_account(tmp_path, monkeypatch, "typed", row_url=SOURCE)
    kwargs = {"explicit_base_url": explicit_url} if explicit_url else {}
    rt = rp.resolve_runtime_provider(requested=ALIAS, target_model="fixture-model", **kwargs)
    assert rt["api_key"] == "fake-derived-fake-alias-grant"
    assert (rt["credential_route"].provenance, rt["credential_route"].owner) == ("pool_derived", ALIAS)


@pytest.mark.parametrize("hook", ["string-raises", "typed-declines", "typed-raises"])
def test_a_separate_accounts_serving_row_that_is_refused_sends_nothing(tmp_path, monkeypatch, hook):
    """The alias account's row serves its route's endpoint, but its hook raises, or a provider that lists its
    endpoints declines: the bind sends no key and the main runtime is refused. The account's saved key never
    goes in the refused row's place (on the base commit, the hook's own error propagates from both)."""
    _alias_account(tmp_path, monkeypatch, hook, row_url=SOURCE)
    assert _alias_bind() == ("", "")
    from agent.credential_pool.runtime import PoolRouteRefused

    with pytest.raises(PoolRouteRefused):
        _alias_main()


def _new_process():
    """A later process: nothing derived is held in memory (the base commit holds nothing there)."""
    try:
        from agent.credential_pool.runtime import retire_routes
    except ImportError:
        return
    retire_routes(PROVIDER, ["one"])


@pytest.mark.parametrize("reader", ["plugin-oauth-client", "aux-discovery-chain", "setup-flow"])
@pytest.mark.parametrize("hook", ["typed", "string"])
def test_a_later_process_sends_the_producers_pair_from_every_pool_reader(tmp_path, monkeypatch, built, hook, reader):
    """After a pick in an earlier process, the plugin-OAuth aux client, the aux discovery chain and the
    setup flow each send the producer's key at its endpoint, never the stored grant. The string cases
    pass on the base commit as guards: there the exchange had been saved over the grant."""
    calls, record = built
    profile = _hooked(tmp_path, monkeypatch, record, "api_key" if reader == "aux-discovery-chain" else "oauth_external", hook)
    pool = load_pool(PROVIDER)
    assert rp.choose_pool_key(pool, PROVIDER).api_key == BEARER  # the earlier process's pick
    pool.set_extra("one", note="a later write in that process")
    _new_process()
    if reader == "plugin-oauth-client":
        auxiliary_client.resolve_provider_client(PROVIDER, "fixture-model")
    elif reader == "aux-discovery-chain":
        auxiliary_client._resolve_api_key_provider()
    else:
        from hermes_cli.model_setup_flows import _plugin_flow_oauth

        monkeypatch.setattr("hermes_cli.auth.get_auth_status", lambda _provider: {"logged_in": True})
        url, key = _plugin_flow_oauth(PROVIDER, profile)
        calls.append((key, url.rstrip("/")))
    assert _pool_sends(calls) == [(BEARER, TARGET)], calls
