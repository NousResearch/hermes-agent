import logging
import shutil
import sys

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from providers.base import ProviderProfile
import providers


@pytest.fixture(autouse=True)
def isolate_provider_registry(monkeypatch):
    for name in ("_REGISTRY", "_ALIASES", "_SOURCES", "_BUNDLED"):
        monkeypatch.setattr(providers, name, dict(getattr(providers, name)))
    cache = providers._PROVIDER_LIST_CACHE
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None if cache is None else list(cache))
    monkeypatch.setattr(providers, "_discovered", providers._discovered)
    monkeypatch.setattr(providers, "_HOME_LAYERS", {})
    # Memos key on the generation, so it only moves forward: a rewound one would revive this test's answers.
    yield
    providers._REGISTRY_GENERATION += 1
    for module in [m for m in sys.modules if m.startswith("_hermes_user_provider")]:
        del sys.modules[module]


def _profile(name: str, *aliases: str) -> ProviderProfile:
    return ProviderProfile(name=name, aliases=aliases)


def _reset_registry() -> None:
    providers._REGISTRY.clear()
    providers._ALIASES.clear()
    providers._SOURCES.clear()
    providers._BUNDLED.clear()
    providers._PROVIDER_LIST_CACHE = None
    providers._discovered = True


def test_list_providers_reuses_cached_snapshot_until_registration_changes():
    _reset_registry()
    first = _profile("alpha")
    providers.register_provider(first)

    listed = providers.list_providers()
    listed.clear()

    assert providers.list_providers() == [first]

    # Hit-path copy guard: mutating a CACHED return must not corrupt the
    # module-level snapshot for later callers (aliasing bug class).
    providers.list_providers().clear()
    assert providers.list_providers() == [first]

    second = _profile("beta")
    providers.register_provider(second)

    assert providers.list_providers() == [first, second]


def test_list_providers_dedupes_aliases_in_cached_snapshot():
    _reset_registry()
    profile = _profile("kimi", "moonshot", "kimi-k2")
    providers.register_provider(profile)

    assert providers.get_provider_profile("moonshot") is profile
    assert providers.list_providers() == [profile]


def test_provider_lookups_reuse_the_home_plugin_stamp_within_its_ttl(tmp_path, monkeypatch):
    """The model-picker hot path must not stat plugin directories per lookup (#119950)."""
    _reset_registry()
    profile = _profile("known")
    providers.register_provider(profile)
    stamp_calls = 0
    original_stamps = providers._plugin_dir_stamps

    def count_stamps(home):
        nonlocal stamp_calls
        stamp_calls += 1
        return original_stamps(home)

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(providers, "_HOME_LAYERS", {})
    monkeypatch.setattr(providers, "_plugin_dir_stamps", count_stamps)
    monkeypatch.setattr(providers, "_scan_home_layer", lambda *_: None)

    assert providers.get_provider_profile("known") is profile
    assert providers.list_providers() == [profile]
    assert providers.get_provider_profile("known") is profile

    assert stamp_calls == 1


def test_api_key_profiles_declare_their_registry_key_env():
    """Every api_key profile backed by an api_key ``PROVIDER_REGISTRY`` row declares that row's key
    variable first in ``env_vars``. Surfaces that read the profile (the provider-catalog e2e
    matrix, doctor, setup prompts) otherwise see a keyless provider. Runs on the default lane so
    the gap is caught even when the change classifier skips the e2e lane (#134320 -> #134385)."""
    from hermes_cli.auth import PROVIDER_REGISTRY

    missing = []
    for profile in providers.list_providers():
        row = PROVIDER_REGISTRY.get(profile.name)
        if profile.auth_type != "api_key" or row is None or row.auth_type != "api_key" or not row.api_key_env_vars:
            continue
        keys = [v for v in profile.env_vars if not v.endswith(("_BASE_URL", "_URL"))]
        if not keys or keys[0] not in row.api_key_env_vars:
            missing.append((profile.name, tuple(profile.env_vars), tuple(row.api_key_env_vars)))
    assert not missing, f"profiles whose env_vars miss their registry key: {missing}"


def _collisions(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "providers" and "last writer wins" in r.getMessage()]


@pytest.mark.parametrize("first, second, key, warning", [
    (("a",), ("a",), "a", "Provider 'a' replaces"),
    (("a", "x"), ("b", "x"), "x", "Alias 'x' of provider 'b' replaces the alias of provider 'a'"),
    (("a", "x"), ("x",), "x", "Provider 'x' replaces the alias of provider 'a'"),
    (("x",), ("b", "x"), "x", "Alias 'x' of provider 'b' masks the provider"),
])
def test_direct_registration_warns_and_the_last_writer_wins(caplog, first, second, key, warning):
    _reset_registry()
    providers.register_provider(_profile(*first))
    winner = _profile(*second)
    with caplog.at_level(logging.WARNING, logger="providers"):
        providers.register_provider(winner)

    assert providers.get_provider_profile(key) is winner
    messages = _collisions(caplog)
    assert len(messages) == 1 and warning in messages[0]


def test_registrations_that_change_no_lookup_do_not_warn(caplog):
    _reset_registry()
    profile = _profile("a", "a", "x")
    with caplog.at_level(logging.WARNING, logger="providers"):
        providers.register_provider(profile)
        providers.register_provider(profile)
    assert _collisions(caplog) == []


def test_bundled_providers_do_not_collide(caplog):
    _reset_registry()
    with caplog.at_level(logging.WARNING, logger="providers"):
        for profile in providers.bundled_profiles():
            providers.register_provider(profile)
    assert _collisions(caplog) == []


def _install(home, plugin: str, *profiles: tuple[str, ...], version: int = 1) -> None:
    root = home / "plugins" / "model-providers" / plugin
    root.mkdir(parents=True, exist_ok=True)
    (root / "plugin.yaml").write_text(f"name: {plugin}\nkind: model-provider\nversion: {version}.0\n")
    lines = ["from providers import register_provider", "from providers.base import ProviderProfile", f"V = {version!r}"]
    lines += [f"register_provider(ProviderProfile(name={name!r}, aliases={tuple(aliases)!r}, "
              f"auth_type='external_process', base_url='process://{plugin}'))" for name, *aliases in profiles]
    (root / "__init__.py").write_text("\n".join(lines) + "\n" + "#" * version)


def _bound(home, fn):
    token = set_hermes_home_override(home)
    try:
        return fn()
    finally:
        reset_hermes_home_override(token)


def _served_by(home, key: str) -> str | None:
    """The plugin (or shared profile) every alias reader agrees serves *key* in *home*."""
    def read():
        profile = providers.get_provider_profile(key)
        if profile is None:
            return None
        own, shared = providers.bound_profile_resolver()(key)
        assert (own or shared) is profile
        assert providers.provider_source(key) == ("user" if own else providers._SOURCES[profile.name])
        return profile.base_url.removeprefix("process://")
    return _bound(home, read)


@pytest.fixture
def homes(tmp_path, monkeypatch):
    _reset_registry()
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(second))
    return first, second


@pytest.mark.parametrize("shared, own, key, warning", [
    (("s",), ("s",), "s", "Provider 's' replaces"),
    (("s", "x"), ("b", "x"), "x", "Alias 'x' of provider 'b' replaces the alias of provider 's'"),
    (("s", "x"), ("x",), "x", "Provider 'x' replaces the alias of provider 's'"),
    (("s",), ("b", "s"), "s", "Alias 's' of provider 'b' masks the provider"),
])
def test_a_home_plugin_wins_over_shared_registrations_in_its_home_only(homes, caplog, shared, own, key, warning):
    first, second = homes
    providers.register_provider(ProviderProfile(name=shared[0], aliases=shared[1:], base_url="process://shared"))
    aliases = dict(providers._ALIASES)
    _install(first, "own", own)

    with caplog.at_level(logging.WARNING, logger="providers"):
        assert _served_by(first, key) == "own"
    assert _served_by(second, key) == "shared"
    assert _served_by(first, key) == "own"
    assert providers._ALIASES == aliases
    messages = _collisions(caplog)
    assert len(messages) == 1 and warning in messages[0]


@pytest.mark.parametrize("a, b, key, warning", [
    (("p",), ("p",), "p", "Provider 'p' replaces"),
    (("p", "x"), ("q", "x"), "x", "Alias 'x' of provider 'q' replaces the alias of provider 'p'"),
    (("p", "x"), ("x",), "x", "Provider 'x' replaces the alias of provider 'p'"),
    (("p",), ("q", "p"), "p", "Alias 'p' of provider 'q' masks the provider"),
])
def test_separately_discovered_plugins_warn_and_the_last_one_wins(homes, caplog, a, b, key, warning):
    first, _ = homes
    _install(first, "a-plugin", a)
    _install(first, "b-plugin", b)

    with caplog.at_level(logging.WARNING, logger="providers"):
        assert _served_by(first, key) == "b-plugin"
        _bound(first, providers.refresh_bound_home)  # an unchanged rescan repeats nothing
    messages = _collisions(caplog)
    assert len(messages) == 1 and warning in messages[0]


def test_a_plugin_colliding_with_itself_warns_once(homes, caplog):
    first, _ = homes
    _install(first, "a-plugin", ("x",), ("q", "x"))
    with caplog.at_level(logging.WARNING, logger="providers"):
        assert _bound(first, lambda: providers.get_provider_profile("x")).name == "q"
    assert len(_collisions(caplog)) == 1


def test_a_reload_takes_neither_a_name_nor_an_alias_across_namespaces(homes, caplog):
    first, _ = homes
    _install(first, "a-plugin", ("p", "x"), ("y",))
    _install(first, "b-plugin", ("x",), ("q", "y"))
    assert (_served_by(first, "x"), _served_by(first, "y")) == ("b-plugin", "b-plugin")

    _install(first, "a-plugin", ("p", "x"), ("y",), version=2)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="providers"):
        _bound(first, providers.refresh_bound_home)
    assert (_served_by(first, "x"), _served_by(first, "y")) == ("b-plugin", "b-plugin")
    assert _served_by(first, "p") == "a-plugin"
    assert _collisions(caplog) == []


def test_a_reload_does_not_reclaim_an_alias_owned_by_another_plugin(homes, caplog):
    first, _ = homes
    _install(first, "a-plugin", ("a", "x"))
    _install(first, "b-plugin", ("b", "x"))
    assert _served_by(first, "x") == "b-plugin"

    _install(first, "a-plugin", ("a", "x"), version=2)
    caplog.clear()
    _bound(first, providers.refresh_bound_home)
    assert _served_by(first, "x") == "b-plugin"
    assert _collisions(caplog) == []


def test_a_reload_keeps_the_plugins_own_alias_over_another_plugins_name(homes, caplog):
    first, _ = homes
    _install(first, "a-plugin", ("x",))
    _install(first, "b-plugin", ("q", "x"))
    assert _served_by(first, "x") == "b-plugin"

    _install(first, "b-plugin", ("q", "x"), version=2)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="providers"):
        _bound(first, providers.refresh_bound_home)
    assert _served_by(first, "x") == "b-plugin"
    assert _collisions(caplog) == []


def test_removing_the_plugin_that_took_an_alias_as_its_name_gives_the_alias_back(homes):
    first, _ = homes
    _install(first, "a-plugin", ("p", "x"))
    _install(first, "b-plugin", ("x",))
    assert _served_by(first, "x") == "b-plugin"

    shutil.rmtree(first / "plugins" / "model-providers" / "b-plugin")
    _bound(first, providers.refresh_bound_home)
    assert _served_by(first, "x") == "a-plugin"


@pytest.fixture
def auth_rows(monkeypatch):
    from hermes_cli import auth_plugin_providers
    from hermes_cli.auth import PROVIDER_REGISTRY

    monkeypatch.setattr(auth_plugin_providers, "PLUGIN_MIRRORED_PROVIDERS",
                        set(auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS))
    rows = list(dict.items(PROVIDER_REGISTRY))
    yield PROVIDER_REGISTRY
    PROVIDER_REGISTRY.clear()
    PROVIDER_REGISTRY.update(rows)


@pytest.mark.parametrize("own", [("claude",), ("mine", "claude")], ids=["as-name", "as-alias"])
def test_auth_follows_the_home_plugin_that_claims_a_bundled_alias(homes, auth_rows, own):
    """The profile (endpoint) and the auth row (key) must name one provider, or a key goes to the wrong URL."""
    from hermes_cli.auth import resolve_provider
    from hermes_cli.models_process_fingerprint import _settings_keys

    first, second = homes
    for profile in providers.bundled_profiles():
        providers.register_provider(profile)
    assert providers._ALIASES["claude"] == "anthropic"
    _install(first, "own", own)

    for _ in range(2):  # neither home's answer leaks into the other's
        assert _bound(first, lambda: providers.get_provider_profile("claude")).name == own[0]
        assert _bound(first, lambda: resolve_provider("claude")) == own[0]
        assert _bound(first, lambda: auth_rows["claude"].id) == own[0]
        assert _bound(first, lambda: _settings_keys("claude")) == ["own", "model-providers/own"]
        assert _bound(second, lambda: providers.get_provider_profile("claude")).name == "anthropic"
        assert _bound(second, lambda: resolve_provider("claude")) == "anthropic"
        assert _bound(second, lambda: _settings_keys("claude")) == []
