import pytest

from providers.base import ProviderProfile
import providers


@pytest.fixture(autouse=True)
def isolate_provider_registry():
    registry = providers._REGISTRY.copy()
    aliases = providers._ALIASES.copy()
    sources = providers._SOURCES.copy()
    provider_list_cache = (
        None
        if providers._PROVIDER_LIST_CACHE is None
        else list(providers._PROVIDER_LIST_CACHE)
    )
    discovered = providers._discovered

    yield

    providers._REGISTRY.clear()
    providers._REGISTRY.update(registry)
    providers._ALIASES.clear()
    providers._ALIASES.update(aliases)
    providers._SOURCES.clear()
    providers._SOURCES.update(sources)
    providers._PROVIDER_LIST_CACHE = provider_list_cache
    providers._discovered = discovered


def _profile(name: str, *aliases: str) -> ProviderProfile:
    return ProviderProfile(name=name, aliases=aliases)


def _reset_registry() -> None:
    providers._REGISTRY.clear()
    providers._ALIASES.clear()
    providers._SOURCES.clear()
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


def test_unregister_provider_removes_profile_aliases_source_and_invalidates_cache():
    _reset_registry()
    alpha = _profile("alpha", "alpha-alias", "alpha-alt")
    beta = _profile("beta", "beta-alias")
    providers.register_provider(alpha)
    providers.register_provider(beta)

    assert providers.list_providers() == [alpha, beta]
    gen_before = providers.registry_generation()

    assert providers.unregister_provider("alpha") is True
    assert providers.registry_generation() == gen_before + 1
    assert providers.get_provider_profile("alpha") is None
    assert providers.get_provider_profile("alpha-alias") is None
    assert providers.get_provider_profile("alpha-alt") is None
    assert "alpha" not in providers._SOURCES
    assert providers.list_providers() == [beta]
    assert providers.get_provider_profile("beta-alias") is beta

    # Unregistering a missing provider is a no-op and does not bump generation.
    gen_after = providers.registry_generation()
    assert providers.unregister_provider("alpha") is False
    assert providers.registry_generation() == gen_after


def test_unregister_provider_refuses_expected_identity_mismatch():
    _reset_registry()
    first = _profile("acme", "acme-v1")
    second = _profile("acme", "acme-v2")
    providers.register_provider(first)
    providers.register_provider(second)

    gen_before = providers.registry_generation()
    assert providers.unregister_provider("acme", expected=first) is False
    assert providers.registry_generation() == gen_before
    assert providers.get_provider_profile("acme") is second
    assert providers.get_provider_profile("acme-v2") is second

    assert providers.unregister_provider("acme", expected=second) is True
    assert providers.get_provider_profile("acme") is None
    assert providers.get_provider_profile("acme-v2") is None


def test_unregister_provider_in_home_layer_respects_expected_and_cleans_aliases():
    _reset_registry()
    shared = _profile("shared", "shared-alias")
    providers.register_provider(shared)

    layer = providers._HomeLayer()
    token = providers._REGISTRATION_TARGET.set(layer)
    try:
        v1 = _profile("local-plug", "lp-1")
        v2 = _profile("local-plug", "lp-2")
        providers.register_provider(v1)
        layer.owner["local-plug"] = "plug_mod"
        providers.register_provider(v2)

        assert providers.unregister_provider("local-plug", expected=v1) is False
        assert layer.registry["local-plug"] is v2

        gen_before = providers.registry_generation()
        assert providers.unregister_provider("local-plug", expected=v2) is True
        assert providers.registry_generation() == gen_before + 1
        assert "local-plug" not in layer.registry
        assert "local-plug" not in layer.owner
        assert "lp-1" not in layer.aliases
        assert "lp-2" not in layer.aliases
    finally:
        providers._REGISTRATION_TARGET.reset(token)

    assert providers.get_provider_profile("shared") is shared
    assert providers.get_provider_profile("shared-alias") is shared


def test_unregister_provider_cleans_auth_registry_mirror_and_protects_builtins():
    from hermes_cli import auth, auth_plugin_providers

    _reset_registry()
    profile_name = "test-unreg-mirrored"
    alias_name = "test-unreg-mirrored-alias"
    profile = ProviderProfile(
        name=profile_name,
        aliases=(alias_name,),
        display_name="Test Unreg Mirrored",
        auth_type="oauth_external",
        base_url="https://example.invalid/v1",
    )
    stale = ProviderProfile(name=profile_name, aliases=(alias_name,))

    try:
        providers.register_provider(profile)
        auth_plugin_providers.sync_plugin_provider_registry()
        assert profile_name in auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS
        assert dict.get(auth.PROVIDER_REGISTRY, profile_name) is not None
        assert dict.get(auth.PROVIDER_REGISTRY, alias_name) is not None

        # Identity mismatch must not disturb the auth mirror.
        assert providers.unregister_provider(profile_name, expected=stale) is False
        assert profile_name in auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS
        assert dict.get(auth.PROVIDER_REGISTRY, profile_name) is not None

        # Matching identity removes primary row, mirrored aliases, and tracking entry.
        assert providers.unregister_provider(profile_name, expected=profile) is True
        assert profile_name not in auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS
        assert dict.get(auth.PROVIDER_REGISTRY, profile_name) is None
        assert dict.get(auth.PROVIDER_REGISTRY, alias_name) is None

        # Built-in auth rows must never be dropped even if shadowed and unregistered.
        builtin_id = next(iter(auth.BUILTIN_PROVIDER_IDS))
        builtin_row = dict.get(auth.PROVIDER_REGISTRY, builtin_id)
        shadow = ProviderProfile(name=builtin_id, auth_type="oauth_external")
        providers.register_provider(shadow)
        assert providers.unregister_provider(builtin_id, expected=shadow) is True
        assert dict.get(auth.PROVIDER_REGISTRY, builtin_id) is builtin_row
    finally:
        dict.pop(auth.PROVIDER_REGISTRY, profile_name, None)
        dict.pop(auth.PROVIDER_REGISTRY, alias_name, None)
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(profile_name)
