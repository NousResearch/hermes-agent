"""#154360 part A: a prepared pool credential is a runtime-only ``CredentialRoute``.

A provider's ``prepare_pool_entry`` may exchange a pool row's durable grant for a short-lived bearer
and endpoint. A typed ``PoolRuntimeCredential`` becomes a ``pool_derived`` route with the row's id,
an opaque generation and the provider's declared origins; a string result becomes a ``pool`` route
held in memory. Neither is ever written over the grant. Real auth store in the test HERMES_HOME,
fake secrets only. New SDK names are imported inside fixtures and tests, so a missing one fails
per test.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

import providers
from agent.credential_pool import PooledCredential, load_pool, read_credential_pool, write_credential_pool
from hermes_cli import runtime_provider as rp
from hermes_cli.auth import PROVIDER_REGISTRY, AuthError, ProviderConfig
from providers.base import ProviderProfile

PROVIDER = "pairprov"
SOURCE = "https://api.individual.example"  # the provider's endpoint, where its rows are entered
TARGET = "https://api.business.example"  # a declared account endpoint an exchange may name
OTHER = "https://unapproved.example"
RELAY = "https://relay.example/v1"  # where a historical string hook moves its row
OPERATOR = "https://relay.operator.example/v1"  # an operator relay configured as model.base_url
AMBIENT = "fake-ambient-env-key"
GRANT = "fake-durable-grant"
BEARER = "fake-derived-bearer"


def _home(tmp_path, monkeypatch, **config):
    """An isolated HERMES_HOME whose main provider is PROVIDER, with an empty auth store."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(json.dumps({"model": {"provider": PROVIDER, "default": "fixture-model"}, **config}))
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {}}))
    monkeypatch.setitem(PROVIDER_REGISTRY, PROVIDER, ProviderConfig(PROVIDER, PROVIDER, "api_key", inference_base_url=SOURCE))
    monkeypatch.setattr(rp, "resolve_provider", lambda *_args, **_kwargs: PROVIDER)
    return home


@pytest.fixture(autouse=True)
def _clean_held():
    try:
        from agent.credential_pool import runtime
    except ImportError:
        yield
        return
    with runtime._LOCK:
        before = set(runtime._HELD)
    yield
    with runtime._LOCK:
        for key in set(runtime._HELD) - before:
            runtime._HELD.pop(key, None)


@pytest.fixture
def home(tmp_path, monkeypatch):
    return _home(tmp_path, monkeypatch)


def _use(monkeypatch, profile):
    original = providers.get_provider_profile
    monkeypatch.setattr(providers, "get_provider_profile", lambda name: profile if name == PROVIDER else original(name))


@pytest.fixture
def pair(home, monkeypatch):
    """A provider whose hook returns typed pairs and renews the selected row."""
    from providers.base import PoolRuntimeCredential

    class PairProfile(ProviderProfile):
        def prepare_pool_entry(self, entry, api_key):
            self.prepared.append((entry.id, api_key))
            if self.during is not None:
                self.during()
            return self.by_row.get(entry.id, self.pair)

        def refresh_pool_runtime_credentials(self, entry, *, reason):
            self.renewed.append((entry.id, entry.access_token, reason))
            return self.renewal

    profile = PairProfile(name=PROVIDER, base_url=SOURCE, credential_pool_base_urls=(SOURCE, TARGET))
    profile.prepared, profile.renewed, profile.by_row, profile.during = [], [], {}, None
    profile.pair = PoolRuntimeCredential(BEARER, TARGET)
    profile.renewal = PoolRuntimeCredential("fake-renewed-bearer")
    _use(monkeypatch, profile)
    return profile


class LegacyProfile(ProviderProfile):
    """A string-returning hook in the historical style (the released Copilot plugin): it exchanges
    the row's raw grant, moves the row to the account's endpoint and returns the exchanged key."""

    moves_row = True

    def prepare_pool_entry(self, entry, api_key):
        self.received.append(api_key)
        if api_key != GRANT:
            return api_key  # already exchanged
        entry.access_token = BEARER
        if self.moves_row:
            entry.base_url = RELAY
        return BEARER


@pytest.fixture
def legacy(home, monkeypatch):
    profile = LegacyProfile(name=PROVIDER, base_url=SOURCE)
    profile.received = []
    _use(monkeypatch, profile)
    return profile


class Exchanging(ProviderProfile):
    """A string hook that leaves its row alone: it returns an exchanged key, or no key at all."""

    declines = False

    def prepare_pool_entry(self, entry, api_key):
        return "" if self.declines else BEARER


def _exchanging(monkeypatch, *, declines=False, owns_secret=False):
    profile = Exchanging(name=PROVIDER, base_url=SOURCE)
    profile.declines = declines
    if owns_secret:  # the provider resolves its own secret (resolve_api_key_secret)
        monkeypatch.setattr(Exchanging, "resolve_api_key_secret", lambda self: ("fake-provider-key", "plugin"))
    _use(monkeypatch, profile)
    return profile


def _row(row_id="one", *, access_token=GRANT, base_url=SOURCE, priority=0, source="manual"):
    return PooledCredential(provider=PROVIDER, id=row_id, label=row_id, priority=priority, source=source,
                            auth_type="api_key", access_token=access_token, base_url=base_url)


def _saved(*rows):
    write_credential_pool(PROVIDER, [row.to_dict() for row in rows])
    return load_pool(PROVIDER)


def _resolve():
    return rp.resolve_runtime_provider(requested=PROVIDER, target_model="fixture-model")


def _ambient(monkeypatch, *, relay=None, env_key=None):
    """An env key the provider would resolve, and model.base_url set to an operator relay."""
    var = "PAIRPROV_FIXTURE_KEY"
    monkeypatch.setitem(PROVIDER_REGISTRY, PROVIDER, ProviderConfig(
        PROVIDER, PROVIDER, "api_key", inference_base_url=SOURCE, api_key_env_vars=(var,)))
    if env_key:
        monkeypatch.setenv(var, env_key)
    if relay:
        model = {"provider": PROVIDER, "default": "fixture-model", "base_url": relay}
        monkeypatch.setattr(rp, "_get_model_config", lambda: dict(model))
    return var


# --- the SDK surface -------------------------------------------------------------------------


def test_the_runtime_credential_is_frozen_typed_and_keeps_its_key_out_of_repr():
    from dataclasses import FrozenInstanceError

    from providers.base import PoolRuntimeCredential

    pair = PoolRuntimeCredential(BEARER, TARGET)
    assert (pair.api_key, pair.base_url, PoolRuntimeCredential(BEARER).base_url) == (BEARER, TARGET, None)
    assert BEARER not in repr(pair)
    with pytest.raises(FrozenInstanceError):
        pair.base_url = SOURCE  # type: ignore[misc]
    for bad in ((None, None), (123, None), (BEARER, 123)):
        with pytest.raises(TypeError):
            PoolRuntimeCredential(*bad)


def test_profile_defaults_keep_existing_providers_unchanged():
    import inspect

    profile = ProviderProfile(name="legacy-default")
    assert profile.prepare_pool_entry(object(), "original-key") == "original-key"
    assert profile.refresh_pool_runtime_credentials(object(), reason="unauthorized") is None
    assert profile.credential_pool_base_urls == ()
    parameter = inspect.signature(ProviderProfile).parameters["credential_pool_base_urls"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


# --- one producer: a typed pair becomes a pool_derived route ---------------------------------


def test_a_typed_pair_becomes_a_pool_derived_route_installed_once(pair):
    pool = _saved(_row())
    picked = rp.choose_pool_key(pool, PROVIDER)
    route = picked.route
    assert picked.api_key == route.key == BEARER
    assert (route.provider, route.owner, route.provenance) == (PROVIDER, PROVIDER, "pool_derived")
    assert (route.base_url, route.credential_id, route.origins) == (TARGET, "one", frozenset({SOURCE, TARGET}))
    assert isinstance(route.generation, str) and route.generation  # plain data: hosted plugins can carry it
    assert BEARER not in repr(route)
    assert rp.choose_pool_key(pool, PROVIDER).route == route  # a later pick reuses it, same generation
    assert pair.prepared == [("one", GRANT)]


def test_an_unnamed_pair_keeps_the_rows_own_endpoint(pair):
    from providers.base import PoolRuntimeCredential

    pair.pair = PoolRuntimeCredential(BEARER)
    route = rp.choose_pool_key(_saved(_row()), PROVIDER).route
    assert (route.key, route.base_url, route.provenance) == (BEARER, SOURCE, "pool_derived")


# --- a pool_derived key never leaves its origins ---------------------------------------------


def test_a_pool_derived_route_admits_only_its_endpoint_inside_its_origins():
    from hermes_cli.route_identity import CredentialRoute

    route = CredentialRoute(PROVIDER, PROVIDER, base_url=TARGET, key=BEARER, provenance="pool_derived",
                            origins=frozenset({SOURCE, TARGET}), credential_id="one", generation="g1")
    assert route.admits(TARGET) and route.admits(TARGET + "/") and route.admits("https://API.business.example:443")
    for url in (SOURCE, TARGET + "/v2", "http://api.business.example", "https://user@api.business.example", OTHER):
        assert not route.admits(url), url
    # Whatever endpoint a pool_derived route names, its key goes nowhere outside its origins.
    assert not dataclasses.replace(route, base_url=RELAY).admits(RELAY)


@pytest.mark.parametrize("named", [
    OTHER, TARGET + "/", TARGET + "/v1", TARGET + ":8443", TARGET + "?tenant=a", "http://api.business.example",
    "https://user@api.business.example", "https://api.business.example.attacker.invalid",
])
def test_a_pair_naming_an_undeclared_endpoint_is_refused(pair, named):
    from providers.base import PoolRuntimeCredential

    pair.pair = PoolRuntimeCredential(BEARER, named)
    pool = _saved(_row())
    assert rp.choose_pool_key(pool, PROVIDER) is None
    assert pool.entries()[0].runtime_api_key == GRANT  # nothing was installed for the row


@pytest.mark.parametrize("ambient", ["env-seeded row", "env key", "auth-store row"])
def test_a_refused_exchange_never_falls_back_to_the_grant_or_an_ambient_key(pair, monkeypatch, ambient):
    """Nothing is resolved, so nothing is sent: not the row's grant (which the API-key rung would read
    from the auth store), not a provider env key."""
    from providers.base import PoolRuntimeCredential

    var = _ambient(monkeypatch, env_key={"env-seeded row": GRANT, "env key": AMBIENT}.get(ambient))
    _saved(_row(source=f"env:{var}" if ambient == "env-seeded row" else "manual"))
    pair.pair = PoolRuntimeCredential(BEARER, OTHER)
    with pytest.raises(AuthError) as refused:
        _resolve()
    assert refused.value.code == "pool_runtime_credential_refused"


@pytest.mark.parametrize("named", [TARGET, None], ids=["named-endpoint", "row-endpoint"])
def test_a_derived_key_is_never_sent_behind_an_operator_relay(pair, monkeypatch, named):
    """model.base_url names a relay that is not a declared origin: the session sends nothing, neither the
    derived bearer (to the relay or around it) nor the grant or an ambient key."""
    from providers.base import PoolRuntimeCredential

    _ambient(monkeypatch, relay=OPERATOR, env_key=AMBIENT)
    _saved(_row())
    pair.pair = PoolRuntimeCredential(BEARER, named)
    with pytest.raises(AuthError) as refused:
        _resolve()
    assert refused.value.code == "pool_runtime_credential_refused"


def test_a_blank_typed_credential_is_refused_without_falling_back_to_the_grant(pair):
    from providers.base import PoolRuntimeCredential

    _saved(_row())
    pair.pair = PoolRuntimeCredential("   ", TARGET)
    with pytest.raises(AuthError) as refused:
        _resolve()
    assert refused.value.code == "pool_runtime_credential_refused"


def test_a_typed_hook_error_is_refused_and_never_logs_its_message(pair, monkeypatch, caplog):
    import logging

    secret = "fake-secret-inside-prepare-error"

    def fail(self, entry, api_key):
        raise RuntimeError(secret)

    _saved(_row())
    monkeypatch.setattr(type(pair), "prepare_pool_entry", fail)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(AuthError) as refused:
        _resolve()
    assert refused.value.code == "pool_runtime_credential_refused"
    assert secret not in str(refused.value) and secret not in caplog.text
    assert "RuntimeError" in caplog.text


def test_a_model_base_url_matching_a_declared_origin_admits_the_derived_key(pair, monkeypatch):
    _ambient(monkeypatch, relay=SOURCE)
    _saved(_row())
    runtime = _resolve()
    assert (runtime["api_key"], runtime["base_url"]) == (BEARER, TARGET)


@pytest.mark.parametrize("moves_row, sent_to", [(True, RELAY), (False, OPERATOR)], ids=["moves-row", "key-only"])
def test_a_legacy_hook_behind_an_operator_relay_sends_what_it_always_sent(legacy, monkeypatch, moves_row, sent_to):
    _ambient(monkeypatch, relay=OPERATOR, env_key=AMBIENT)
    legacy.moves_row = moves_row
    _saved(_row())
    runtime = _resolve()
    assert (runtime["api_key"], runtime["base_url"]) == (BEARER, sent_to)


# The documented exception: hermes_cli.auth's API-key rung reads a hooked row's stored grant in these
# cases, as before, unless the provider resolves its own secret (resolve_api_key_secret).
OWNS_SECRET = pytest.mark.parametrize("owns_secret", [False, True], ids=["generic-rung", "own-resolver"])


@OWNS_SECRET
def test_with_no_row_in_rotation_the_api_key_rung_answers_a_hooked_provider_as_before(home, monkeypatch, owns_secret):
    _exchanging(monkeypatch, owns_secret=owns_secret)
    _saved(_row()).mark_exhausted_and_rotate(status_code=429, credential_id="one")
    assert _resolve()["api_key"] == ("fake-provider-key" if owns_secret else GRANT)


@OWNS_SECRET
def test_a_string_hook_that_returns_no_key_leaves_the_api_key_rung_as_before(home, monkeypatch, owns_secret):
    _exchanging(monkeypatch, declines=True, owns_secret=owns_secret)
    _saved(_row())
    assert _resolve()["api_key"] == ("fake-provider-key" if owns_secret else GRANT)


@OWNS_SECRET
def test_a_hook_that_lists_its_endpoints_and_returns_no_key_sends_nothing(pair, monkeypatch, owns_secret):
    """Neither the stored grant nor the provider's own key goes in the derived key's place."""
    if owns_secret:
        monkeypatch.setattr(type(pair), "resolve_api_key_secret", lambda self: ("fake-provider-key", "plugin"))
    _saved(_row())
    pair.pair = None
    with pytest.raises(AuthError, match="not admitted"):
        _resolve()


@pytest.mark.parametrize("change", ["grant", "bookkeeping"])
def test_a_grant_replaced_while_the_hook_runs_never_gets_its_result(pair, home, change):
    """Compare-and-install: the hook runs outside the pool lock; a peer that signs the row in again
    meanwhile wins, while a bookkeeping-only write does not void the exchange."""
    pool = _saved(_row())

    def peer_writes():
        write_credential_pool(PROVIDER, [_row(access_token="fake-peer-grant" if change == "grant" else GRANT).to_dict()])
        pool.set_extra("one", note="adopted while the exchange ran")

    pair.during = peer_writes
    picked = rp.choose_pool_key(pool, PROVIDER)
    (live,) = pool.entries()
    if change == "grant":
        assert picked is None
        assert (live.access_token, live.runtime_api_key) == ("fake-peer-grant", "fake-peer-grant")
    else:
        assert picked.route.key == live.runtime_api_key == BEARER
    assert BEARER not in (home / "auth.json").read_text(encoding="utf-8")


# --- sessions preparing one row at once all send the route installed first ------------------


def test_sessions_racing_a_string_hooks_exchange_both_send_it(home, monkeypatch):
    """A second session picks the row while the first one's exchange runs (the hook performs that pick
    once). The first then takes the route the second installed from the same grant: both send the
    exchanged key, as before, and neither falls to the API-key rung's stored grant."""
    second = []

    class Racing(ProviderProfile):  # the historical (released Copilot) shape: exchange and update the row
        def prepare_pool_entry(self, entry, api_key):
            if not second:
                second.append(None)
                second[0] = _resolve()  # the other session, while this exchange runs
            entry.access_token = "fake-exchanged-" + api_key
            return entry.access_token

    _use(monkeypatch, Racing(name=PROVIDER, base_url=SOURCE))
    _saved(_row())
    first = _resolve()
    assert [(r["api_key"], r["base_url"]) for r in (first, second[0])] == [("fake-exchanged-" + GRANT, SOURCE)] * 2


def test_sessions_racing_a_typed_exchange_both_send_the_route_installed_first(pair):
    """The same race for a typed pair: the first session takes the second's pool_derived route for the
    unchanged grant instead of refusing."""
    second = []

    def second_session():
        pair.during = None
        second.append(_resolve())

    pair.during = second_session
    _saved(_row())
    first = _resolve()
    assert first["credential_route"] == second[0]["credential_route"]
    assert (first["api_key"], first["credential_route"].provenance) == (BEARER, "pool_derived")
    assert pair.prepared == [("one", GRANT), ("one", GRANT)]


@pytest.mark.parametrize("typed", [True, False], ids=["typed", "string"])
def test_a_row_signed_in_again_mid_exchange_sends_the_route_held_for_its_new_grant(home, monkeypatch, typed):
    """The row is signed in again on disk while the first session's exchange runs on the old grant, and a
    second session (the hook performs its pick once, on its own pool load) installs a route from the new
    grant. The first session adopts that route without clobbering it, carries the new row's metadata, and
    never sends the old grant."""
    second = []

    class Regranted(ProviderProfile):
        def prepare_pool_entry(self, entry, api_key):
            if not second:
                second.append(None)
                write_credential_pool(PROVIDER, [_row(access_token="fake-new-grant", source="manual:new").to_dict()])
                second[0] = _resolve()
            key = "fake-derived-from-" + api_key
            if not typed:
                return key
            from providers.base import PoolRuntimeCredential
            return PoolRuntimeCredential(key)

    declared: dict[str, Any] = {"credential_pool_base_urls": (SOURCE,)} if typed else {}
    _use(monkeypatch, Regranted(name=PROVIDER, base_url=SOURCE, **declared))
    _saved(_row())
    first = _resolve()
    assert first["api_key"] == second[0]["api_key"] == "fake-derived-from-fake-new-grant"
    assert first.get("credential_route") == second[0].get("credential_route")
    assert first["source"] == "manual:new"
    assert load_pool(PROVIDER).entries()[0].runtime_api_key == "fake-derived-from-fake-new-grant"


def test_a_warm_string_hook_regranted_mid_exchange_adopts_the_new_grant(home, monkeypatch):
    """A warmed string-hooked row re-granted while a later exchange returns the previous key still goes
    through compare-and-install and adopts the new grant's route instead of leaking the old grant."""
    armed, second = [False], []

    class WarmString(ProviderProfile):
        def prepare_pool_entry(self, entry, api_key):
            if armed[0] and not second:
                second.append(None)
                write_credential_pool(PROVIDER, [_row(access_token="fake-new-grant").to_dict()])
                second[0] = _resolve()
            return "fake-exchanged-" + api_key

    _use(monkeypatch, WarmString(name=PROVIDER, base_url=SOURCE))
    _saved(_row())
    assert _resolve()["api_key"] == "fake-exchanged-" + GRANT  # warms the held route for GRANT
    armed[0] = True
    first = _resolve()
    assert first["api_key"] == second[0]["api_key"] == "fake-exchanged-fake-new-grant"


@pytest.mark.parametrize("event", ["regrant", "renewal"])
def test_runtime_resolution_uses_its_chosen_route_after_a_concurrent_regrant_or_renewal(pair, monkeypatch, event):
    """Once choose_pool_key returns a route, resolving the runtime reads key and endpoint from that route
    directly rather than re-reading the row: a concurrent re-grant never leaks the stored grant and a
    concurrent renewal never splits the new key onto the old endpoint."""
    from agent.credential_pool.runtime import renew_route
    from providers.base import PoolRuntimeCredential

    pair.pair = PoolRuntimeCredential(BEARER, SOURCE)
    pair.renewal = PoolRuntimeCredential("fake-renewed-bearer", TARGET)
    _saved(_row())
    orig_choose, fired = rp.choose_pool_key, [False]

    def interleaved_choose(*args, **kwargs):
        picked = orig_choose(*args, **kwargs)
        if not fired[0] and picked is not None:
            fired[0] = True
            if event == "regrant":
                write_credential_pool(PROVIDER, [_row(access_token="fake-new-grant").to_dict()])
                orig_choose(load_pool(PROVIDER), PROVIDER, fail_closed=True)
            else:
                assert picked.route is not None
                renew_route(picked.pool, picked.route, reason="unauthorized")
        return picked

    monkeypatch.setattr(rp, "choose_pool_key", interleaved_choose)
    runtime = _resolve()
    route = runtime["credential_route"]
    assert (runtime["api_key"], runtime["base_url"]) == (route.key, route.base_url) == (BEARER, SOURCE)


def test_a_removed_row_never_installs_its_exchange_while_an_env_row_stays_hydrated(pair, home, monkeypatch):
    """Store reconciliation in the producer sees a row removed from disk mid-hook and drops its exchange,
    without dehydrating a reference-only env row whose tokens are intentionally absent on disk."""
    from agent.credential_pool.runtime import held_route

    var = _ambient(monkeypatch, env_key=GRANT)
    env_pool = load_pool(PROVIDER)
    assert any(row.source == f"env:{var}" for row in env_pool.entries())
    assert read_credential_pool(PROVIDER)[0].get("access_token") in (None, "")

    def blank_tokens_on_disk():
        auth_path = home / "auth.json"
        store = json.loads(auth_path.read_text(encoding="utf-8"))
        store["credential_pool"][PROVIDER][0]["access_token"] = ""
        auth_path.write_text(json.dumps(store), encoding="utf-8")

    pair.during = blank_tokens_on_disk
    runtime = _resolve()
    assert (runtime["api_key"], runtime["base_url"]) == (BEARER, TARGET)
    # Now a stored row removed from disk while the hook runs must not install its route.
    monkeypatch.delenv(var, raising=False)
    _saved(_row())
    pair.during = lambda: write_credential_pool(PROVIDER, [], removed_ids=["one"])
    with pytest.raises(AuthError) as refused:
        _resolve()
    assert refused.value.code == "pool_runtime_credential_refused"
    assert held_route(_row()) is None


# --- the runtime carries the route its key came from (runtime["credential_route"]) -----------


def test_the_runtime_carries_the_route_its_key_came_from(pair):
    _saved(_row())
    runtime = _resolve()
    route = runtime["credential_route"]
    assert (runtime["api_key"], runtime["base_url"]) == (route.key, route.base_url) == (BEARER, TARGET)
    assert (route.provenance, route.credential_id, runtime["credential_pool"].provider) == ("pool_derived", "one", PROVIDER)


def test_a_provider_without_a_hook_resolves_its_row_as_stored(home, monkeypatch):
    _use(monkeypatch, ProviderProfile(name=PROVIDER, base_url=SOURCE))
    _saved(_row())
    runtime = _resolve()
    assert (runtime["api_key"], runtime["base_url"]) == (GRANT, SOURCE)


# --- derived bearers are never persisted -----------------------------------------------------


def test_a_derived_bearer_never_reaches_the_auth_store(pair, home):
    pool = _saved(_row(), _row("two", access_token="fake-second-grant", priority=1))
    assert rp.choose_pool_key(pool, PROVIDER).api_key == BEARER
    pool.set_extra("one", note="bookkeeping")
    assert pool.commit("one") is not None
    pool.mark_exhausted_and_rotate(status_code=429, credential_id="two")
    assert [(row["id"], row["access_token"]) for row in read_credential_pool(PROVIDER)] == [
        ("one", GRANT), ("two", "fake-second-grant")]
    assert BEARER not in (home / "auth.json").read_text(encoding="utf-8")
    assert pool.entries()[0].access_token == GRANT
    # In this process the row still sends its exchanged key after a reload: no second exchange.
    reloaded = next(row for row in load_pool(PROVIDER).entries() if row.id == "one")
    assert (reloaded.access_token, reloaded.runtime_api_key, reloaded.runtime_base_url) == (GRANT, BEARER, TARGET)
    assert pair.prepared == [("one", GRANT)]


def test_a_peer_grant_change_retires_the_derived_route(pair, home):
    pool = _saved(_row())
    first = rp.choose_pool_key(pool, PROVIDER).route
    write_credential_pool(PROVIDER, [_row(access_token="fake-peer-grant").to_dict()])  # another process signs in again
    pool.set_extra("one", note="a stale writer")
    assert read_credential_pool(PROVIDER)[0]["access_token"] == "fake-peer-grant"
    again = rp.choose_pool_key(pool, PROVIDER).route
    assert pair.prepared == [("one", GRANT), ("one", "fake-peer-grant")]
    assert again.generation != first.generation
    assert BEARER not in (home / "auth.json").read_text(encoding="utf-8")


def test_a_legacy_hooks_exchange_never_replaces_the_stored_grant(legacy, home):
    pool = _saved(_row())
    assert rp.choose_pool_key(pool, PROVIDER).api_key == BEARER
    pool.set_extra("one", note="bookkeeping")
    (disk,) = read_credential_pool(PROVIDER)
    assert (disk["access_token"], disk["base_url"]) == (GRANT, SOURCE)
    assert (pool.entries()[0].access_token, pool.entries()[0].base_url) == (GRANT, SOURCE)
    assert BEARER not in (home / "auth.json").read_text(encoding="utf-8")


# --- string-returning preparation hooks keep their behaviour ---------------------------------


def test_a_legacy_hooks_key_and_endpoint_are_still_what_the_runtime_sends(legacy):
    _saved(_row())
    runtime = _resolve()
    assert (runtime["api_key"], runtime["base_url"]) == (BEARER, RELAY)


def test_the_main_session_sends_a_string_hooks_key_though_the_hook_leaves_its_row_alone(home, monkeypatch):
    """The main session sends what the hook returns, as the pool's own pick already returned it. It used to
    send the row's stored secret unless the hook also wrote its key onto the row (the released Copilot
    plugin's shape, pinned by test_a_legacy_hooks_key_and_endpoint_are_still_what_the_runtime_sends)."""
    _exchanging(monkeypatch)
    _saved(_row())
    runtime = _resolve()
    assert (runtime["api_key"], runtime["base_url"]) == (BEARER, SOURCE)


def test_a_legacy_hook_is_always_handed_the_durable_grant(legacy):
    pool = _saved(_row())
    for _ in range(2):
        assert rp.choose_pool_key(pool, PROVIDER).api_key == BEARER
    assert legacy.received and set(legacy.received) == {GRANT}


def test_a_legacy_hooks_result_is_a_pool_route_held_in_memory(legacy):
    pool = _saved(_row())
    route = rp.choose_pool_key(pool, PROVIDER).route
    assert (route.provenance, route.key, route.base_url, route.credential_id) == ("pool", BEARER, RELAY, "one")
    assert (pool.entries()[0].runtime_api_key, pool.entries()[0].runtime_base_url) == (BEARER, RELAY)
