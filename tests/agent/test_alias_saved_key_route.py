"""A saved key goes only where its route goes, on the primary and the auxiliary path alike (#87526).

An alias that owns its own pool (the user entered rows under ``seats-alt``) is a separate account:
the profile's resolver and pool must not stand in while its rows cool. A key saved for the provider
(``model.key_env``) belongs to the configured endpoint, so a URL override alone cannot move it.
"""

import logging
import time
from collections import Counter
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

from agent import auxiliary_client
from agent.auxiliary_client import _ResolveRequest, _resolve_api_key_branch, resolve_provider_client
from agent.credential_pool import read_credential_pool
from hermes_cli import config as hermes_config
from hermes_cli import runtime_provider as rp
from hermes_cli import secret_snapshot
from hermes_cli.auth import ACTUAL_LOCAL_NOAUTH_PLACEHOLDER, PROVIDER_REGISTRY, AuthError, ProviderConfig
from hermes_cli.route_identity import normalize_route_base_url
from providers import get_provider_profile
from tests.agent.test_credential_pool_profile_alias import (  # their autouse fixtures apply here too
    COPILOT_URL, ZEN_URL, _clean_client_cache, _cooling, _edit_store, _home, _own_provider_registry, _plugin, _row)

DEFAULT_URL = "https://seats.example/v1"
CONFIGURED_URL = "https://seats.example/desktop/v1"
FOREIGN_URL = "https://other.example/desktop/v1"
DESKTOP_ENV = "DESKTOP_SEAT"
REGISTRY_ENV = "SEATS_TEST_KEY"
SAVED_KEY = "independent-saved-key"


def _exchanging_seats(home, exchange, secret, **registration):
    """Register ``seats`` (alias ``seats-alt``), which exchanges its own grant in ``resolve_api_key_secret`` as
    Copilot does: the exchange touches ``exchange`` and returns ``secret``."""
    registration = {"auth_type": "api_key", **registration}
    _plugin(home, "seats", f'''
class Seats(ProviderProfile):
    def resolve_api_key_secret(self):
        from pathlib import Path
        Path({str(exchange)!r}).touch()
        return {secret!r}
register_provider(Seats(name="seats", aliases=("seats-alt",), base_url={COPILOT_URL!r}, env_vars=({REGISTRY_ENV!r},),
                        **{registration!r}))
''')


def _resolver_only_seats(tmp_path, monkeypatch, *, cooled=False, desktop_key=None):
    """``seats`` exchanges its own grant (``_exchanging_seats``); the user entered a row under the alias
    ``seats-alt``. Returns the file the canonical exchange touches."""
    row = _row(1, "seat-fixture", COPILOT_URL)
    config = {"model": {"provider": "seats", "key_env": DESKTOP_ENV}} if desktop_key else None
    home = _home(tmp_path, monkeypatch, config=config, pool={"seats-alt": [_cooling(row) if cooled else row]})
    if desktop_key:
        (home / ".env").write_text(f"{DESKTOP_ENV}={desktop_key}\n", encoding="utf-8")
    exchange = tmp_path / "canonical-exchange"
    _exchanging_seats(home, exchange, ("prepared-canonical-seat", "credential_pool:seats"))
    return exchange


@pytest.fixture
def cooled_alias(tmp_path, monkeypatch):
    """``seats-alt`` holds one cooled row the user entered (a separate account); ``model`` is spelled
    ``spelling`` with ``base_url`` (and ``key_env`` when it names the desktop pointer), and ``env`` is the
    profile's ``.env``. The returned files mark keyed discovery (``api_mode_for_model`` given a key) and a
    keyed endpoint hook (``runtime_base_url`` given a key, answering ``hook_url``)."""
    def configure(key_env, *, spelling="seats", base_url=CONFIGURED_URL, env=None, hook_url=None):
        model_cfg = {"provider": spelling, "base_url": base_url}
        if key_env == DESKTOP_ENV:
            model_cfg["key_env"] = key_env
        home = _home(tmp_path, monkeypatch, config={"model": model_cfg}, pool={
            "seats-alt": [_cooling(_row(1, "alias-fixture", CONFIGURED_URL))],
        })
        env = env or {key_env: SAVED_KEY}
        (home / ".env").write_text("".join(f"{name}={value}\n" for name, value in env.items()), encoding="utf-8")
        marks = SimpleNamespace(discovery=tmp_path / "keyed-discovery", endpoint_hook=tmp_path / "keyed-endpoint-hook")
        _plugin(home, "seats", f'''
from pathlib import Path

class Seats(ProviderProfile):
    def runtime_base_url(self, *, api_key, default, env_url):
        if api_key:
            Path({str(marks.endpoint_hook)!r}).touch()
        return {hook_url!r}

    def api_mode_for_model(self, model, *, api_key=None):
        if api_key is not None:
            Path({str(marks.discovery)!r}).touch()
        return "chat_completions"

register_provider(Seats(name="seats", aliases=("seats-alt", "seats-alt2"), base_url={DEFAULT_URL!r},
                        auth_type="api_key", env_vars=({REGISTRY_ENV!r},)))
''')
        return marks

    return configure


def _auxiliary_pair(alias, url=None, model="mock"):
    """``(key, endpoint)`` of the client the auxiliary path builds for ``alias``, else ``(None, None)``."""
    client, _ = resolve_provider_client(alias, model, explicit_base_url=url, pool_choice=rp.PoolChoice(model))
    if client is None:
        return None, None
    try:
        return client.api_key, str(client.base_url).rstrip("/")
    finally:
        client.close()


@pytest.mark.parametrize("key_env", [DESKTOP_ENV, REGISTRY_ENV], ids=["desktop", "registry"])
@pytest.mark.parametrize(("url", "admitted"), [
    (DEFAULT_URL, False),  # the provider's own default is not this account's configured endpoint
    ("https://SEATS.example:443/desktop/v1/", True),
], ids=["provider-default", "configured-route"])
def test_url_only_cooled_alias_keeps_saved_key_on_its_configured_route(cooled_alias, key_env, url, admitted):
    """A separate account draws only on the rows the user entered under it (``load_pool`` seeds the provider's
    env keys into the provider's own pool, never the alias's), so a saved key reaches it only where its route
    admits the URL, on the primary and the auxiliary path. The lookup is key-only: no endpoint hook runs."""
    marks = cooled_alias(key_env)
    runtime = rp.resolve_runtime_provider(requested="seats-alt", explicit_base_url=url, target_model="mock")
    assert (runtime["base_url"], runtime["api_key"], marks.discovery.exists()) == (
        url.rstrip("/"), SAVED_KEY if admitted else "", admitted,
    )
    assert runtime.get("credential_pool") is None
    assert _auxiliary_pair("seats-alt", url)[0] == (SAVED_KEY if admitted else None)
    assert not marks.endpoint_hook.exists()


def test_cooled_alias_preserves_an_independent_explicit_pair(cooled_alias):
    cooled_alias(DESKTOP_ENV)
    runtime = rp.resolve_runtime_provider(requested="seats-alt", explicit_base_url=FOREIGN_URL,
                                          explicit_api_key="independent-explicit-key", target_model="mock")
    assert (runtime["base_url"], runtime["api_key"]) == (FOREIGN_URL, "independent-explicit-key")
    assert runtime.get("credential_pool") is None


def test_a_cached_auxiliary_client_never_hands_the_providers_env_key_to_a_foreign_url(cooled_alias):
    """Before this fix the auxiliary client cache peeked its key from the alias's own pool and passed it on as an
    explicit key, so a provider env key seeded there went to the caller's foreign base_url with it."""
    cooled_alias(REGISTRY_ENV)
    assert auxiliary_client._get_cached_client("seats-alt", "mock", base_url=FOREIGN_URL)[0] is None


@pytest.mark.parametrize("configured", ["https://operator@seats.example/desktop/v1", "http://seats.example/desktop/v1"],
                         ids=["userinfo", "plaintext"])
def test_a_configured_endpoint_takes_the_saved_key_only_where_the_route_admits_it(cooled_alias, configured):
    """With no explicit URL the primary resolver admits the saved key at the configured endpoint by the same
    rule as an explicit URL and the auxiliary path: TLS (plaintext only to loopback) and no userinfo."""
    cooled_alias(DESKTOP_ENV, base_url=configured)
    with pytest.raises(AuthError, match="No usable credentials"):
        rp.resolve_runtime_provider(requested="seats-alt", target_model="mock")
    assert _auxiliary_pair("seats-alt") == (None, None)


def test_a_user_plugin_endpoint_hook_never_moves_a_separate_accounts_saved_key(cooled_alias):
    """A user plugin's ``runtime_base_url`` hook places the provider's own account. A separate account's saved key
    stays on its route's endpoint (here the registry default), on the primary and the auxiliary path."""
    marks = cooled_alias(DESKTOP_ENV, base_url="", hook_url=FOREIGN_URL)
    runtime = rp.resolve_runtime_provider(requested="seats-alt", target_model="mock")
    assert (runtime["base_url"], runtime["api_key"]) == (DEFAULT_URL, SAVED_KEY)
    assert _auxiliary_pair("seats-alt") == (SAVED_KEY, DEFAULT_URL)
    assert not marks.endpoint_hook.exists()


@pytest.mark.parametrize(("spelling", "key", "endpoint", "elsewhere"), [
    ("seats-alt", SAVED_KEY, CONFIGURED_URL, DEFAULT_URL),
    ("seats-alt2", "registry-fixture", DEFAULT_URL, CONFIGURED_URL),
], ids=["own-alias", "sibling-alias"])
def test_a_model_config_spelled_by_an_alias_binds_only_that_alias(cooled_alias, spelling, key, endpoint, elsewhere):
    """``model.provider`` may spell the alias itself: its ``key_env`` and ``base_url`` are then the separate
    account's saved key and endpoint, on the primary and the auxiliary path. A sibling alias's are another
    account's: the separate account keeps the provider's env key on the provider's own endpoint."""
    cooled_alias(DESKTOP_ENV, spelling=spelling, env={DESKTOP_ENV: SAVED_KEY, REGISTRY_ENV: "registry-fixture"})
    runtime = rp.resolve_runtime_provider(requested="seats-alt", target_model="mock")
    assert (runtime["base_url"], runtime["api_key"]) == (endpoint, key)
    assert _auxiliary_pair("seats-alt") == (key, endpoint)
    assert rp.resolve_runtime_provider(requested="seats-alt", explicit_base_url=elsewhere, target_model="mock")["api_key"] == ""
    assert _auxiliary_pair("seats-alt", elsewhere) == (None, None)


@pytest.mark.parametrize(("cooled", "desktop_key", "explicit_key", "expected_key"), [
    (False, None, None, "seat-fixture"),
    (True, None, None, None),
    (True, "independent-desktop-key", None, "independent-desktop-key"),
    (True, None, "independent-explicit-key", "independent-explicit-key"),
], ids=["ready", "cooled", "desktop-key", "explicit-key"])
def test_an_auxiliary_alias_never_probes_the_profile_resolver(tmp_path, monkeypatch, cooled, desktop_key, explicit_key,
                                                             expected_key):
    exchange = _resolver_only_seats(tmp_path, monkeypatch, cooled=cooled, desktop_key=desktop_key)
    choice = rp.PoolChoice("mock")
    client, model = resolve_provider_client("seats-alt", "mock", explicit_api_key=explicit_key, pool_choice=choice)
    try:
        assert (client.api_key if client is not None else None, exchange.exists()) == (expected_key, False)
        assert model == ("mock" if expected_key else None)
        assert getattr(choice.pool, "provider", None) == (None if cooled else "seats-alt")
    finally:
        if client is not None:
            client.close()


@pytest.mark.parametrize("choice_requested", [True, False], ids=["pool-choice", "no-pool-choice"])
@pytest.mark.parametrize(("target", "explicit", "expected"), [
    ("https://other.example", None, None),
    (COPILOT_URL.replace("githubcopilot.com", "githubcopilot.com:443"), None, "independent-desktop-key"),
    ("https://other.example", "explicit-fixture", "explicit-fixture"),
], ids=["foreign-host", "equivalent-port", "explicit-pair"])
def test_an_auxiliary_url_alone_never_moves_a_saved_alias_key(tmp_path, monkeypatch, choice_requested, target, explicit,
                                                             expected):
    exchange = _resolver_only_seats(tmp_path, monkeypatch, cooled=True, desktop_key="independent-desktop-key")
    choice = rp.PoolChoice("mock") if choice_requested else None
    client, model = resolve_provider_client("seats-alt", "mock", explicit_api_key=explicit, explicit_base_url=target,
                                            pool_choice=choice)
    try:
        assert (client.api_key if client is not None else None, exchange.exists()) == (expected, False)
        assert model == ("mock" if expected else None)
        assert choice is None or choice.picked is None
        assert explicit is None or str(client.base_url).rstrip("/") == target
    finally:
        if client is not None:
            client.close()


@pytest.mark.parametrize("explicit", [None, COPILOT_URL], ids=["configured", "explicit-default"])
def test_a_cooled_alias_keeps_an_independent_desktop_env_pointer(tmp_path, monkeypatch, explicit):
    home = _home(tmp_path, monkeypatch, config={"model": {"provider": "seats", "key_env": DESKTOP_ENV}}, pool={
        "seats-alt": [_cooling(_row(1, "alias-fixture", COPILOT_URL))],
    })
    (home / ".env").write_text(f"{DESKTOP_ENV}=independent-desktop-key\n", encoding="utf-8")
    _exchanging_seats(home, tmp_path / "canonical-exchange", None)
    runtime = rp.resolve_runtime_provider(requested="seats-alt", explicit_base_url=explicit, target_model="mock")
    assert runtime["api_key"] == "independent-desktop-key"
    assert not (tmp_path / "canonical-exchange").exists()


@pytest.mark.parametrize("explicit", [None, COPILOT_URL], ids=["configured", "explicit-default"])
def test_a_cooled_alias_never_takes_a_key_the_profile_resolves_from_its_own_pool(tmp_path, monkeypatch, explicit):
    home = _home(tmp_path, monkeypatch, pool={
        "seats": [_row(1, "canonical-seat", COPILOT_URL)],
        "seats-alt": [_cooling(_row(2, "alias-seat", COPILOT_URL))],
    })
    _exchanging_seats(home, tmp_path / "canonical-exchange", ("prepared-canonical-seat", "credential_pool:seats"),
                      auth_type="seats-login", registry_auth_type="api_key")
    if explicit:
        runtime = rp.resolve_runtime_provider(requested="seats-alt", explicit_base_url=explicit, target_model="mock")
        assert not runtime["api_key"]
    else:
        with pytest.raises(AuthError, match="No usable credentials"):
            rp.resolve_runtime_provider(requested="seats-alt", target_model="mock")
    assert not (tmp_path / "canonical-exchange").exists()


AMBIENT, AMBIENT_ALIAS = "ambient-seats", "ambient-seats-alt"
LOGIN, BROKER = "SEATS_TEST_LOGIN", "SEATS_TEST_BROKER_TOKEN"
LOGINS = {DESKTOP_ENV: "desktop-fixture", LOGIN: "login-fixture", BROKER: "broker-fixture"}


def _ambient_seats(tmp_path, monkeypatch, key_env, env):
    """``ambient-seats`` holds its own account in ambient logins (Copilot reads ``GH_TOKEN``): ``LOGIN``, which its
    registry row lists, and ``BROKER``, which only its plugin's login flow lists. The user entered one row, now
    cooling, under the alias; ``model.key_env`` is ``key_env`` and the profile's ``.env`` holds ``env``. Returns
    that ``.env`` and the file the canonical exchange touches."""
    model = {"provider": AMBIENT, **({"key_env": key_env} if key_env else {})}
    home = _home(tmp_path, monkeypatch, config={"model": model}, pool={
        AMBIENT: [_row(0, "canonical-fixture", COPILOT_URL)],
        AMBIENT_ALIAS: [_cooling(_row(1, "alias-fixture", COPILOT_URL))],
    })
    env_path, exchange = home / ".env", tmp_path / "canonical-exchange"
    env_path.write_text("".join(f"{name}={value}\n" for name, value in env.items()), encoding="utf-8")
    monkeypatch.setitem(PROVIDER_REGISTRY, AMBIENT, ProviderConfig(
        AMBIENT, "Ambient Seats", "api_key", inference_base_url=COPILOT_URL, api_key_env_vars=(LOGIN,)))
    _plugin(home, AMBIENT, f'''
class Seats(ProviderProfile):
    def seed_pool_credentials(self, *, suppressed_sources, explicitly_configured):
        return []  # no eligible row; the login requires exchange, not generic env seeding
    def resolve_api_key_secret(self):
        from pathlib import Path
        Path({str(exchange)!r}).touch()
        return None
register_provider(Seats(name={AMBIENT!r}, aliases=({AMBIENT_ALIAS!r},), base_url={COPILOT_URL!r},
                        ambient_credentials=True, auth_type="seats-login", registry_auth_type="api_key",
                        env_vars=({LOGIN!r}, {BROKER!r})))
''')
    assert BROKER in get_provider_profile(AMBIENT).env_vars  # a login the registry row omits
    assert BROKER not in PROVIDER_REGISTRY[AMBIENT].api_key_env_vars
    return env_path, exchange


def _secret_reads(monkeypatch):
    """Reads of the pointer and the logins from the profile's secrets (process env included), by name."""
    reads, read_value = Counter(), secret_snapshot.prefer_profile_value

    def counted(name, *args, **kwargs):
        if name in LOGINS:
            reads[name] += 1
        return read_value(name, *args, **kwargs)

    monkeypatch.setattr(secret_snapshot, "prefer_profile_value", counted)
    return reads


def test_a_cooled_alias_of_an_ambient_profile_takes_an_independent_desktop_key(tmp_path, monkeypatch):
    """A profile with ambient logins holds its own account in them. A separate alias takes a desktop pointer that
    names none of them and copies none of their values; each name is read once, the login both lists too."""
    _env, exchange = _ambient_seats(tmp_path, monkeypatch, DESKTOP_ENV, LOGINS)
    reads = _secret_reads(monkeypatch)
    runtime = rp.resolve_runtime_provider(requested=AMBIENT_ALIAS, target_model="mock")
    assert (runtime["api_key"], runtime["source"], runtime.get("credential_pool")) == (
        "desktop-fixture", DESKTOP_ENV, None)
    assert reads == Counter(dict.fromkeys(LOGINS, 1))
    assert not exchange.exists()


@pytest.mark.parametrize(("key_env", "desktop", "read"), [
    (BROKER, "desktop-fixture", False),  # refused before any value is read
    (DESKTOP_ENV, "broker-fixture", True),
    (None, "desktop-fixture", False),
], ids=["names-a-login", "copies-a-login", "no-pointer"])
def test_a_cooled_alias_of_an_ambient_profile_never_takes_one_of_its_logins(tmp_path, monkeypatch, key_env, desktop,
                                                                           read):
    _env, exchange = _ambient_seats(tmp_path, monkeypatch, key_env, {**LOGINS, DESKTOP_ENV: desktop})
    reads = _secret_reads(monkeypatch)
    with pytest.raises(AuthError, match="No usable credentials"):
        rp.resolve_runtime_provider(requested=AMBIENT_ALIAS, target_model="mock")
    assert reads == (Counter(dict.fromkeys(LOGINS, 1)) if read else Counter())
    assert not exchange.exists()


@pytest.mark.parametrize("where", ["profile-secrets", "process-env"])
def test_a_pointer_copying_a_login_is_refused_though_the_values_rotate_between_reads(tmp_path, monkeypatch, where):
    """The pointer and the logins are read once into one mapping, so the copy is caught though the values rotate
    meanwhile: the profile's secrets after their snapshot, or the process env once the pointer was read."""
    env = {**LOGINS, DESKTOP_ENV: "login-fixture"} if where == "profile-secrets" else {LOGIN: "login-fixture"}
    env_path, exchange = _ambient_seats(tmp_path, monkeypatch, DESKTOP_ENV, env)
    rotated = []
    if where == "profile-secrets":
        read_snapshot = secret_snapshot.current_profile_secret_snapshot

        def rotate_after_snapshot():  # the pointer copies the login within either snapshot, not across them
            old = read_snapshot()
            env_path.write_text(env_path.read_text(encoding="utf-8").replace("login-fixture", "rotated-fixture"),
                                encoding="utf-8")
            rotated.append(where)
            return old

        monkeypatch.setattr(secret_snapshot, "current_profile_secret_snapshot", rotate_after_snapshot)
    else:  # the pointer copies a login, both only in the process env
        for name in (DESKTOP_ENV, BROKER):
            monkeypatch.setenv(name, "copied-fixture")
        read_environ = hermes_config._scoped_environ_get

        def rotate_after_pointer(name):
            value = read_environ(name)
            if name == DESKTOP_ENV:
                for login in (DESKTOP_ENV, BROKER):
                    monkeypatch.setenv(login, "rotated-fixture")
                rotated.append(where)
            return value

        monkeypatch.setattr(hermes_config, "_scoped_environ_get", rotate_after_pointer)
    with pytest.raises(AuthError, match="No usable credentials"):
        rp.resolve_runtime_provider(requested=AMBIENT_ALIAS, target_model="mock")
    assert rotated and not exchange.exists()


def test_a_key_pointer_repeating_a_registry_variable_is_read_once(tmp_path, monkeypatch):
    """The saved-key lookup reads each name once, so two reads of one name can never disagree."""
    home = _home(tmp_path, monkeypatch, config={"model": {"provider": "seats", "key_env": REGISTRY_ENV}},
                 pool={"seats-alt": [_cooling(_row(1, "alias-fixture", COPILOT_URL))]})
    _exchanging_seats(home, tmp_path / "canonical-exchange", None)
    real, reads = hermes_config.get_env_value_prefer_dotenv, []

    def counted(name, *args, **kwargs):
        reads.extend([name] if name == REGISTRY_ENV else [])
        return real(name, *args, **kwargs)

    monkeypatch.setattr(hermes_config, "get_env_value_prefer_dotenv", counted)
    with pytest.raises(AuthError, match="No usable credentials"):
        rp.resolve_runtime_provider(requested="seats-alt", target_model="mock")
    assert reads == [REGISTRY_ENV]


@pytest.mark.parametrize("seeding", ["registry-env", "profile-hook"])
def test_an_ambient_profiles_logins_never_seed_a_separate_accounts_pool(tmp_path, monkeypatch, seeding):
    """A profile with ambient logins holds its own account in them. ``load_pool`` seeds them (from the
    registry's env vars, or through the profile's own hook) into the profile's pool only, never into the
    pool of an alias the user entered rows for, which would hand them to that separate account."""
    provider, alias, login = AMBIENT, AMBIENT_ALIAS, LOGIN
    home = _home(tmp_path, monkeypatch, config={"model": {"provider": provider}}, pool={
        alias: [_cooling(_row(1, "alias-fixture", COPILOT_URL))],
    })
    (home / ".env").write_text(f"{login}=login-fixture\n", encoding="utf-8")
    seeded = tmp_path / "profile-seeding"
    hook = (f"    def seed_pool_credentials(self, *, suppressed_sources, explicitly_configured):\n"
            f"        Path({str(seeded)!r}).touch()\n"
            f"        return [{{'source': 'env:{login}', 'access_token': 'login-fixture', 'base_url': {COPILOT_URL!r}}}]\n")
    _plugin(home, provider, f'''
from pathlib import Path

class Seats(ProviderProfile):
{hook if seeding == "profile-hook" else "    pass"}

register_provider(Seats(name={provider!r}, aliases=({alias!r},), base_url={COPILOT_URL!r}, ambient_credentials=True,
                        auth_type="seats-login", registry_auth_type="api_key", env_vars=({login!r},)))
''')
    with pytest.raises(AuthError, match="No usable credentials"):
        rp.resolve_runtime_provider(requested=alias, target_model="mock")
    assert _auxiliary_pair(alias) == (None, None)
    assert [row["source"] for row in read_credential_pool(alias)] == ["manual"]
    assert not seeded.exists()


def test_a_pool_load_failure_is_logged_without_its_message(tmp_path, monkeypatch, caplog):
    """A plugin's seeding error can quote the credential it was reading."""
    _home(tmp_path, monkeypatch)
    marker = "opaque-seeding-exception-sentinel"

    def fail(_name):
        raise RuntimeError(marker)

    monkeypatch.setattr(rp, "load_pool", fail)
    with caplog.at_level(logging.DEBUG, logger=rp.__name__):
        resolve_provider_client("opencode", "glm-5", pool_choice=rp.PoolChoice("glm-5"))
    assert "Could not load" in caplog.text
    assert marker not in caplog.text


class _CountedDefault:
    """A registry row that counts reads of its default endpoint (``inference_base_url``), the endpoint of last
    resort."""

    def __init__(self, row):
        self.row, self.reads = row, 0

    def __getattr__(self, name):
        if name == "inference_base_url":
            self.reads += 1
        return getattr(self.row, name)


@pytest.mark.parametrize(("resolved_url", "reads"), [("https://resolved.example/v1", 0), ("", 1)],
                         ids=["resolver-url", "registry-default"])
def test_the_registry_default_endpoint_is_read_only_when_the_resolver_supplies_none(tmp_path, monkeypatch, resolved_url,
                                                                                   reads):
    """Z.AI's resolver supplies the endpoint, or none; ``pconfig`` is a counting stand-in whose id does not matter."""
    _home(tmp_path, monkeypatch)
    pconfig = _CountedDefault(SimpleNamespace(id="seats", api_key_env_vars=(REGISTRY_ENV,), base_url_env_var="",
                                              inference_base_url=DEFAULT_URL))
    req = _ResolveRequest(provider="zai", original_provider="zai", model="glm-5", async_mode=False, raw_codex=False,
                          explicit_base_url=None, explicit_api_key=None, api_mode=None, main_runtime=None,
                          is_vision=False, task=None)
    client, _model = _resolve_api_key_branch(req, pconfig, lambda _provider: {"api_key": "count-key",
                                                                               "base_url": resolved_url})
    assert client is not None
    with client:
        assert (str(client.base_url).rstrip("/"), pconfig.reads) == (resolved_url or DEFAULT_URL, reads)


RELAY_URL = "https://relay.example/zen/v1"
ZEN_ENV_KEY = "zen-env-fixture"
ALIAS_ROW_KEY = "alias-row-fixture"


def _opencode(tmp_path, monkeypatch, model, *, row_url=ZEN_URL, cooled=True, providers=None):
    """``opencode`` holds one row the user entered (a separate account of OpenCode Zen); the profile's ``.env`` holds
    OpenCode Zen's own key, which the separate account may send only where its route admits."""
    row = _row(1, ALIAS_ROW_KEY, row_url)
    config = {"model": {"default": "glm-5", **model}, **({"providers": providers} if providers else {})}
    home = _home(tmp_path, monkeypatch, config=config, pool={"opencode": [_cooling(row) if cooled else row]})
    (home / ".env").write_text(f"OPENCODE_ZEN_API_KEY={ZEN_ENV_KEY}\n", encoding="utf-8")


def _sent(requested, url=None, model="glm-5"):
    """``(key, final URL)`` the primary resolver, the auxiliary path and the cached auxiliary client ('every path'
    below) send for ``requested``, each ``(None, None)`` when it sends no key."""
    try:
        runtime = rp.resolve_runtime_provider(requested=requested, explicit_base_url=url, target_model=model)
        primary = (runtime["api_key"], runtime["base_url"].rstrip("/")) if runtime["api_key"] else (None, None)
    except AuthError:
        primary = (None, None)
    cached, _ = auxiliary_client._get_cached_client(requested, model, base_url=url)
    return primary, _auxiliary_pair(requested, url, model), (
        (cached.api_key, str(cached.base_url).rstrip("/")) if cached else (None, None))


@pytest.mark.parametrize("url", [None, RELAY_URL], ids=["configured", "explicit-url"])
def test_a_configured_separate_account_sends_its_saved_key_without_reading_the_default(tmp_path, monkeypatch, url):
    """``model.base_url`` under the alias's spelling is the separate account's endpoint: the primary resolver, the
    auxiliary path and the cached client send the provider's saved key there, finding that route (and that no
    ``providers:`` entry owns it) without reading the registry default, also when the caller passes that URL
    explicitly (``_explicit_api_key_provider``)."""
    _opencode(tmp_path, monkeypatch, {"provider": "opencode", "base_url": RELAY_URL})
    counted = _CountedDefault(PROVIDER_REGISTRY["opencode-zen"])
    monkeypatch.setitem(PROVIDER_REGISTRY, "opencode-zen", counted)
    assert PROVIDER_REGISTRY["opencode-zen"] is counted
    assert (_sent("opencode", url), counted.reads) == (((ZEN_ENV_KEY, RELAY_URL),) * 3, 0)


@pytest.mark.parametrize("spelling", ["opencode-zen", "opencode"], ids=["canonical-config", "alias-config"])
def test_an_endpoint_a_providers_entry_owns_takes_that_entrys_key_on_every_path(tmp_path, monkeypatch, spelling):
    """A ``providers:`` entry that owns the configured relay declares the relay's key: every path sends that key
    there, and OpenCode Zen's saved key never goes to the relay, whichever spelling the config uses."""
    _opencode(tmp_path, monkeypatch, {"provider": spelling, "base_url": RELAY_URL}, providers={
        "zen-relay": {"base_url": RELAY_URL, "api_key": "relay-entry-fixture", "default_model": "glm-5"}})
    assert _sent("opencode") == ((("relay-entry-fixture", RELAY_URL),) * 3)


@pytest.mark.parametrize(("entry_url", "url"), [
    ("https://Relay.Example/zen/v1", None), ("https://relay.example:443/zen/v1", None),
    (RELAY_URL, "https://RELAY.example/zen/v1"), (RELAY_URL, "https://relay.example:443/zen/v1"),
], ids=["entry-host-case", "entry-default-port", "url-host-case", "url-default-port"])
def test_an_entry_owned_relay_spelled_another_way_keeps_the_entrys_key(tmp_path, monkeypatch, entry_url, url):
    """The relay a ``providers:`` entry owns is one endpoint however the entry or the URL called spells its host
    (case, the default port): every path sends the entry's key there, never OpenCode Zen's saved key."""
    _opencode(tmp_path, monkeypatch, {"provider": "opencode", "base_url": RELAY_URL}, providers={
        "zen-relay": {"base_url": entry_url, "api_key": "relay-entry-fixture", "default_model": "glm-5"}})
    assert {(key, normalize_route_base_url(sent_url)) for key, sent_url in _sent("opencode", url)} == {
        ("relay-entry-fixture", RELAY_URL)}


@pytest.mark.parametrize(("configured", "earlier_url", "later_url", "expected"), [
    (RELAY_URL, "https://Relay.Example:443/zen/v1", RELAY_URL, "exact-relay-fixture"),
    ("https://RELAY.example/zen/v1", RELAY_URL, "https://RELAY.example/zen/v1", "exact-relay-fixture"),
    (RELAY_URL, "https://Relay.Example:443/zen/v1", "https://RELAY.example/zen/v1", None),
], ids=["one-spells-it-as-called", "one-spells-it-as-configured", "neither-does"])
def test_the_entry_spelling_a_relay_as_called_owns_it_over_another_spelling(tmp_path, monkeypatch, configured,
                                                                            earlier_url, later_url, expected):
    """Two entries spell one relay differently. The one that spells it as the config and the call do owns it, as on
    the canonical spelling's path, though an equivalent spelling comes first. When neither does, the URL is ambiguous:
    it counts as owned and no key goes out on any path (``declared_endpoint_key``'s rule)."""
    _opencode(tmp_path, monkeypatch, {"provider": "opencode", "base_url": configured}, providers={
        "aaa-relay": {"base_url": earlier_url, "api_key": "equivalent-relay-fixture", "default_model": "glm-5"},
        "zzz-relay": {"base_url": later_url, "api_key": "exact-relay-fixture", "default_model": "glm-5"}})
    assert {key for key, _sent_url in _sent("opencode")} == {expected}


@pytest.mark.parametrize(("row_url", "url", "expected"), [
    (ZEN_URL, "https://other.example/zen/v1", (None, None)),
    (RELAY_URL, None, (ZEN_ENV_KEY, ZEN_URL)),
], ids=["foreign-url", "row-for-another-endpoint"])
def test_a_live_alias_row_is_sent_only_to_the_endpoint_it_was_entered_for(tmp_path, monkeypatch, row_url, url, expected):
    """The primary pool rung, the auxiliary path and the cached client pick a separate account's rows by one rule:
    only a row entered for the URL the call goes to. A row for another endpoint never travels to this one."""
    _opencode(tmp_path, monkeypatch, {"provider": "opencode"}, row_url=row_url, cooled=False)
    assert _sent("opencode", url) == (expected,) * 3


@pytest.mark.parametrize("leave", [lambda rows: rows.pop(), lambda rows: rows.append(_cooling(rows.pop()))],
                         ids=["removed", "benched"])
def test_a_cached_auxiliary_client_drops_the_alias_row_it_sends_once_that_row_leaves(tmp_path, monkeypatch, leave):
    """A separate account's cached auxiliary client is keyed on the row its route sends at the URL called, not on
    the pool's first row (here one entered for another endpoint): once another process removes or benches that
    row, the next call builds no client."""
    home = _home(tmp_path, monkeypatch, config={"model": {"provider": "opencode", "default": "glm-5"}},
                 pool={"opencode": [_row(0, "relay-row", RELAY_URL), _row(1, "zen-row", ZEN_URL)]})
    assert getattr(auxiliary_client._get_cached_client("opencode", "glm-5")[0], "api_key", None) == "zen-row"
    _edit_store(home, lambda pools: leave(pools["opencode"]))
    assert auxiliary_client._get_cached_client("opencode", "glm-5")[0] is None


@pytest.mark.parametrize("cooldowns", [{}, {"another-model": time.time() + 3600}],
                         ids=["live", "cooling-for-another-model"])
def test_a_side_task_of_a_separate_account_bills_its_main_turns_row(tmp_path, monkeypatch, cooldowns):
    """Under ``round_robin`` the main turn's pick moves the pool on. A side task on the same separate account sends
    the row its conversation sends (``main_pool_row``) while that row serves the URL called and the model the side
    task runs, as on a shared pool: a cooldown for another model leaves it the pick."""
    _home(tmp_path, monkeypatch, config={"model": {"provider": "opencode", "default": "glm-5"},
                                         "credential_pool_strategies": {"opencode": "round_robin"}},
          pool={"opencode": [{**_row(0, "zen-row-a"), "model_cooldowns": cooldowns}, _row(1, "zen-row-b")]})
    runtime = rp.resolve_runtime_provider(requested="opencode", target_model="glm-5")
    client, _ = auxiliary_client._get_cached_client("opencode", "glm-5", main_runtime=runtime)
    assert (runtime["api_key"], getattr(client, "api_key", None)) == ("zen-row-a", "zen-row-a")
    assert rp.resolve_runtime_provider(requested="opencode", target_model="glm-5")["api_key"] == "zen-row-b"


@pytest.mark.parametrize("later_model", ["glm-5", "another-model"], ids=["steady", "config-reloaded-after-the-pick"])
def test_a_side_task_picks_its_separate_accounts_row_for_the_model_it_is_built_for(tmp_path, monkeypatch, later_model):
    """A cached auxiliary call that names no model is built for the provider's auxiliary model (here ``glm-5``),
    and the row it sends is picked for that model: one cooling only for another model still serves it. The model is
    resolved once, so a config reload after the pick never pairs that row with a model it is cooling for."""
    _home(tmp_path, monkeypatch, config={"model": {"provider": "opencode", "default": "glm-5"}},
          pool={"opencode": [{**_row(0, "zen-row-a"), "model_cooldowns": {"another-model": time.time() + 3600}},
                             _row(1, "zen-row-b")]})
    models = iter(["glm-5"])
    monkeypatch.setattr(auxiliary_client, "_get_aux_model_for_provider", lambda _provider: next(models, later_model))
    client, model = auxiliary_client._get_cached_client("opencode")
    assert (getattr(client, "api_key", None), model) == ("zen-row-a", "glm-5")


class _RequestBuilt(BaseException):
    """Raised where the request would be built, so nothing goes out and no ``except Exception`` swallows it."""


def _nvidia_catalogue_id():
    """An NVIDIA ``vendor/model`` catalogue id whose bare model name no other catalogue id shares."""
    from hermes_cli.models import static_catalog
    ids = [entry for entry in static_catalog("nvidia") or [] if "/" in entry]
    names = [entry.split("/", 1)[1] for entry in ids]
    return next(entry for entry, name in zip(ids, names) if names.count(name) == 1)


@pytest.mark.parametrize("path", ["cached", "call_llm"])
@pytest.mark.parametrize("spelling", ["mimo", "nim"], ids=["xiaomi", "nvidia"])
def test_a_side_task_naming_no_model_sends_the_providers_spelling_of_it(tmp_path, monkeypatch, spelling, path):
    """A side task on an alias account that names no model sends the main model as its provider spells it, as the
    canonical spelling does: Xiaomi's lowercase id, NVIDIA's ``vendor/`` catalogue id. The model as configured only
    picks the row and keys and builds the client."""
    provider = {"mimo": "xiaomi", "nim": "nvidia"}[spelling]
    expected = "mimo-v2.5-pro" if provider == "xiaomi" else _nvidia_catalogue_id()
    configured = "MiMo-V2.5-Pro" if provider == "xiaomi" else expected.split("/", 1)[1]
    pconfig = PROVIDER_REGISTRY[provider]
    home = _home(tmp_path, monkeypatch, config={"model": {"provider": spelling, "default": configured}},
                 pool={spelling: [_row(0, "alias-row-fixture", pconfig.inference_base_url)]})
    (home / ".env").write_text(f"{pconfig.api_key_env_vars[0]}=saved-key-fixture\n", encoding="utf-8")
    sent = []

    def build_request(_provider, model, *args, **kwargs):
        sent.append(model)
        raise _RequestBuilt

    monkeypatch.setattr(auxiliary_client, "_build_call_kwargs", build_request)
    if path == "cached":
        sent.append(auxiliary_client._get_cached_client(spelling)[1])
    else:
        with pytest.raises(_RequestBuilt):
            auxiliary_client.call_llm(task="compression", provider=spelling, messages=[{"role": "user", "content": "hi"}])
    assert sent == [expected]


@pytest.mark.parametrize("implicit_first", [True, False], ids=["implicit-first", "explicit-first"])
@pytest.mark.parametrize(("spelling", "main_model"), [("mimo", "MiMo-V2.5-Pro"), ("opencode", "kimi-k2")],
                         ids=["xiaomi", "opencode"])
def test_side_tasks_with_and_without_a_model_share_the_cache_as_if_each_ran_alone(tmp_path, monkeypatch, spelling,
                                                                                 main_model, implicit_first):
    """A side task naming no model and one naming the main model, on one separate account, in either order: each
    gets the model it gets on a fresh cache. The client cache is keyed on the model the client is built for (the
    provider's auxiliary model, else the main model), and a hit hands back the caller's model."""
    pconfig = PROVIDER_REGISTRY[{"mimo": "xiaomi", "opencode": "opencode-zen"}[spelling]]
    home = _home(tmp_path, monkeypatch, config={"model": {"provider": spelling, "default": main_model}},
                 pool={spelling: [_row(0, "alias-row-fixture", pconfig.inference_base_url)]})
    (home / ".env").write_text(f"{pconfig.api_key_env_vars[0]}=saved-key-fixture\n", encoding="utf-8")
    runtime = {**rp.resolve_runtime_provider(requested=spelling, target_model=main_model), "model": main_model}

    def model_for(model):
        return auxiliary_client._get_cached_client(spelling, model, main_runtime=runtime)[1]

    alone = {}
    for model in (None, main_model):
        auxiliary_client._client_cache.clear()
        alone[model] = model_for(model)
    auxiliary_client._client_cache.clear()
    order = (None, main_model) if implicit_first else (main_model, None)
    assert [model_for(model) for model in order] == [alone[model] for model in order]


@pytest.mark.parametrize("url", [None, FOREIGN_URL], ids=["route-endpoint", "foreign-url"])
def test_a_separate_account_with_no_key_for_the_url_builds_and_caches_no_auxiliary_client(tmp_path, monkeypatch, url):
    """Where a separate account's route has no key for the URL called, the cached auxiliary path builds no client
    and caches nothing, and reads the saved key once: the resolver is not asked again, so a saved key that appears
    meanwhile is neither sent nor kept under the keyless route, where it would outlive its removal."""
    _opencode(tmp_path, monkeypatch, {"provider": "opencode"})
    real, reads = hermes_config.get_env_value_prefer_dotenv, []

    def appearing(name, *args, **kwargs):  # empty for the route's first read, set from then on
        if name != "OPENCODE_ZEN_API_KEY":
            return real(name, *args, **kwargs)
        reads.append(name)
        return "appearing-fixture" if len(reads) > 1 else ""

    monkeypatch.setattr(hermes_config, "get_env_value_prefer_dotenv", appearing)
    assert auxiliary_client._get_cached_client("opencode", "glm-5", base_url=url)[0] is None
    assert (len(reads), auxiliary_client._client_cache) == (1, {})


@pytest.mark.parametrize("spelling", ["actual", "aci"])
def test_a_keyless_actual_alias_account_still_gets_the_loopback_placeholder(tmp_path, monkeypatch, spelling):
    """Actual's local daemon takes no key. An alias account whose only row cools still gets the no-auth placeholder
    at the loopback URL from the cached auxiliary path, as the resolver's rungs give it."""
    url = "http://127.0.0.1:7777/v1"
    _home(tmp_path, monkeypatch, config={"model": {"provider": spelling, "default": "m", "base_url": url}},
          pool={"aci": [_cooling(_row(0, "cooled-fixture", url))]})
    client, model = auxiliary_client._get_cached_client("aci", "m")
    try:
        assert (getattr(client, "api_key", None), str(getattr(client, "base_url", "")).rstrip("/"), model) == (
            ACTUAL_LOCAL_NOAUTH_PLACEHOLDER, url, "m")
    finally:
        if client is not None:
            client.close()


@pytest.mark.parametrize("configured", ["https://opencode.ai/zen", "https://opencode.ai/zen/go/v1"], ids=["no-v1", "go-path"])
def test_a_saved_key_is_admitted_at_the_url_the_request_goes_to(tmp_path, monkeypatch, configured):
    """OpenCode rewrites a configured URL before the request (``/v1``, the family's relay path). The route binds,
    and every path sends the saved key to, that final URL."""
    _opencode(tmp_path, monkeypatch, {"provider": "opencode", "base_url": configured})
    assert _sent("opencode") == ((ZEN_ENV_KEY, ZEN_URL),) * 3


def _kimi(tmp_path, monkeypatch, *, pool, providers=None):
    config = {"model": {"provider": "kimi-coding", "default": "kimi-k2-turbo-preview"},
              **({"providers": providers} if providers else {})}
    home = _home(tmp_path, monkeypatch, config=config, pool=pool)
    (home / ".env").write_text("KIMI_API_KEY=sk-kimi-fixture-0001\n", encoding="utf-8")
    return home


def _kimi_code(pair):
    return pair[0], str(pair[1] or "").removesuffix("/v1")


def test_a_bundled_profiles_endpoint_hook_places_a_separate_accounts_saved_key(tmp_path, monkeypatch):
    """Kimi's in-repo endpoint hook sends an ``sk-kimi-`` key to Kimi Code (Moonshot's default rejects it). It places
    a separate account's saved key the same way, and the route binds that URL on the primary and auxiliary path."""
    _kimi(tmp_path, monkeypatch, pool={"kimi": [_cooling(_row(1, ALIAS_ROW_KEY, "https://api.moonshot.ai/v1"))]})
    sent = _sent("kimi", model="kimi-k2-turbo-preview")
    assert {_kimi_code(pair) for pair in sent} == {("sk-kimi-fixture-0001", "https://api.kimi.com/coding")}


@pytest.mark.parametrize("cause", ["custom-endpoint-claim", "unreadable-store"])
def test_kimi_resolves_its_key_as_on_main_when_its_alias_is_no_separate_account(tmp_path, monkeypatch, cause):
    """Only rows the user entered make an alias a separate account. With a ``providers:`` entry named like the
    profile, or an auth store the binding check cannot read, ``kimi`` is none: its key and endpoint resolve as
    the profile's, and Kimi's in-repo hook still sends the ``sk-kimi-`` key to Kimi Code."""
    claim = {"kimi-coding": {"api": "https://proxy.example/v1", "transport": "chat_completions"}}
    home = _kimi(tmp_path, monkeypatch, pool={}, providers=claim if cause == "custom-endpoint-claim" else None)
    if cause == "unreadable-store":
        (home / "auth.json").unlink()
        (home / "auth.json").mkdir()
    runtime = rp.resolve_runtime_provider(requested="kimi", target_model="kimi-k2-turbo-preview")
    assert _kimi_code((runtime["api_key"], runtime["base_url"].rstrip("/"))) == (
        "sk-kimi-fixture-0001", "https://api.kimi.com/coding")
