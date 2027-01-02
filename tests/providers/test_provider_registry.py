import pytest

from providers.base import ProviderProfile
import providers


@pytest.fixture(autouse=True)
def isolate_provider_registry():
    registry = providers._REGISTRY.copy()
    aliases = providers._ALIASES.copy()
    sources = providers._SOURCES.copy()
    bundled = providers._BUNDLED.copy()
    owned_aliases = {k: set(v) for k, v in providers._OWNED_MIRROR_ALIASES.items()}
    provider_list_cache = (
        None
        if providers._PROVIDER_LIST_CACHE is None
        else list(providers._PROVIDER_LIST_CACHE)
    )
    discovered = providers._discovered

    yield

    with providers._REGISTRY_LOCK:
        providers._REGISTRY.clear()
        providers._REGISTRY.update(registry)
        providers._ALIASES.clear()
        providers._ALIASES.update(aliases)
        providers._SOURCES.clear()
        providers._SOURCES.update(sources)
        providers._BUNDLED.clear()
        providers._BUNDLED.update(bundled)
        providers._OWNED_MIRROR_ALIASES.clear()
        providers._OWNED_MIRROR_ALIASES.update(owned_aliases)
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


def test_unregister_provider_cleans_historical_aliases_without_touching_other_providers():
    from hermes_cli import auth, auth_plugin_providers

    _reset_registry()
    name = "test-hist-alias"
    other_name = "test-other-provider"
    old_alias = "test-hist-old"
    new_alias = "test-hist-new"
    shared_stolen_alias = "test-hist-stolen"

    v1 = ProviderProfile(
        name=name,
        aliases=(old_alias, shared_stolen_alias),
        display_name="Hist V1",
        auth_type="oauth_external",
        base_url="https://v1.example.invalid/v1",
    )
    v2 = ProviderProfile(
        name=name,
        aliases=(new_alias,),
        display_name="Hist V2",
        auth_type="oauth_external",
        base_url="https://v2.example.invalid/v1",
    )
    other = ProviderProfile(
        name=other_name,
        aliases=(shared_stolen_alias,),
        display_name="Other Provider",
        auth_type="oauth_external",
        base_url="https://other.example.invalid/v1",
    )

    try:
        providers.register_provider(v1)
        auth_plugin_providers.sync_plugin_provider_registry()
        assert dict.get(auth.PROVIDER_REGISTRY, old_alias) is not None
        assert dict.get(auth.PROVIDER_REGISTRY, shared_stolen_alias).id == name

        # Replace with a changed alias set and let another provider claim shared_stolen_alias.
        providers.register_provider(v2)
        providers.register_provider(other)
        auth_plugin_providers.sync_plugin_provider_registry()
        other_row = dict.get(auth.PROVIDER_REGISTRY, other_name)
        assert other_row is not None
        auth.PROVIDER_REGISTRY[shared_stolen_alias] = other_row

        assert providers.unregister_provider(name, expected=v2) is True
        assert name not in auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS
        assert dict.get(auth.PROVIDER_REGISTRY, name) is None
        assert dict.get(auth.PROVIDER_REGISTRY, old_alias) is None
        assert dict.get(auth.PROVIDER_REGISTRY, new_alias) is None
        assert providers.get_provider_profile(old_alias) is None
        assert providers.get_provider_profile(new_alias) is None
        # Other provider's row and its claimed alias must remain intact.
        assert dict.get(auth.PROVIDER_REGISTRY, other_name) is other_row
        assert dict.get(auth.PROVIDER_REGISTRY, shared_stolen_alias) is other_row
    finally:
        for key in (name, other_name, old_alias, new_alias, shared_stolen_alias):
            dict.pop(auth.PROVIDER_REGISTRY, key, None)
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(name)
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(other_name)


def test_unregister_provider_refuses_bundled_and_restores_bundled_fallback():
    from hermes_cli import auth, auth_plugin_providers

    # Ensure real bundled providers are discovered.
    bundled_actual = providers.get_provider_profile("actual")
    assert bundled_actual is not None
    assert providers.bundled_profile("actual") is bundled_actual

    # Refuses removal of the live bundled profile.
    gen_before = providers.registry_generation()
    assert providers.unregister_provider("actual") is False
    assert providers.unregister_provider("actual", expected=bundled_actual) is False
    assert providers.registry_generation() == gen_before
    assert providers.get_provider_profile("actual") is bundled_actual

    # Overriding a bundled provider and then unregistering restores the bundled fallback.
    override_alias = "actual-test-override-alias"
    override = ProviderProfile(
        name="actual",
        aliases=(override_alias,),
        display_name="Actual Override",
        auth_type=bundled_actual.auth_type,
        base_url="https://override.example.invalid/v1",
    )
    try:
        providers.register_provider(override)
        assert providers.get_provider_profile("actual") is override
        assert providers.get_provider_profile(override_alias) is override

        assert providers.unregister_provider("actual", expected=override) is True
        assert providers.get_provider_profile("actual") is bundled_actual
        assert providers.provider_source("actual") == "bundled"
        assert providers.get_provider_profile(override_alias) is None
        assert dict.get(auth.PROVIDER_REGISTRY, override_alias) is None

        # Restored bundled profile still cannot be unregistered.
        assert providers.unregister_provider("actual") is False
        assert providers.get_provider_profile("actual") is bundled_actual
    finally:
        dict.pop(auth.PROVIDER_REGISTRY, override_alias, None)
        if providers.get_provider_profile("actual") is override:
            providers.unregister_provider("actual", expected=override)


def test_unregister_provider_preserves_cross_home_isolation(tmp_path, monkeypatch):
    from hermes_cli import auth, auth_plugin_providers
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    _reset_registry()
    slug = "cross-home-prov"
    home_a = tmp_path / "home_a"
    home_b = tmp_path / "home_b"
    home_a.mkdir()
    home_b.mkdir()
    monkeypatch.setattr(providers, "_HOME_LAYERS", {})
    monkeypatch.setattr(providers, "_scan_home_layer", lambda *_: None)

    p_a = ProviderProfile(
        name=slug,
        aliases=("ch-alias-a",),
        display_name="Home A Prov",
        auth_type="oauth_external",
        base_url="https://a.example.invalid/v1",
    )
    p_b = ProviderProfile(
        name=slug,
        aliases=("ch-alias-b",),
        display_name="Home B Prov",
        auth_type="oauth_external",
        base_url="https://b.example.invalid/v1",
    )

    try:
        tok_a = set_hermes_home_override(home_a)
        try:
            layer_a, _, _ = providers._bound_home_layer()
            t_reg = providers._REGISTRATION_TARGET.set(layer_a)
            try:
                providers.register_provider(p_a)
            finally:
                providers._REGISTRATION_TARGET.reset(t_reg)
            auth_plugin_providers.sync_plugin_provider_registry()
        finally:
            reset_hermes_home_override(tok_a)

        tok_b = set_hermes_home_override(home_b)
        try:
            layer_b, _, _ = providers._bound_home_layer()
            t_reg = providers._REGISTRATION_TARGET.set(layer_b)
            try:
                providers.register_provider(p_b)
            finally:
                providers._REGISTRATION_TARGET.reset(t_reg)
            auth_plugin_providers.sync_plugin_provider_registry()
        finally:
            reset_hermes_home_override(tok_b)

        # Unregistering from Home A must keep Home B's registration and auth mirror intact.
        t_reg = providers._REGISTRATION_TARGET.set(layer_a)
        try:
            assert providers.unregister_provider(slug, expected=p_a) is True
        finally:
            providers._REGISTRATION_TARGET.reset(t_reg)

        tok_a = set_hermes_home_override(home_a)
        try:
            assert providers.get_provider_profile(slug) is None
            assert slug not in auth.PROVIDER_REGISTRY
        finally:
            reset_hermes_home_override(tok_a)

        tok_b = set_hermes_home_override(home_b)
        try:
            assert providers.get_provider_profile(slug) is p_b
            assert slug in auth.PROVIDER_REGISTRY
            assert dict.get(auth.PROVIDER_REGISTRY, "ch-alias-a") is None
        finally:
            reset_hermes_home_override(tok_b)

        # Once Home B also unregisters, the mirrored row is removed completely.
        t_reg = providers._REGISTRATION_TARGET.set(layer_b)
        try:
            assert providers.unregister_provider(slug, expected=p_b) is True
        finally:
            providers._REGISTRATION_TARGET.reset(t_reg)
        assert slug not in auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS
        assert dict.get(auth.PROVIDER_REGISTRY, slug) is None
    finally:
        for k in (slug, "ch-alias-a", "ch-alias-b"):
            dict.pop(auth.PROVIDER_REGISTRY, k, None)
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(slug)


def test_unregister_and_register_same_name_race_is_identity_safe():
    import threading

    _reset_registry()
    name = "race-prov"

    for i in range(40):
        old = _profile(name, f"old-{i}")
        new = _profile(name, f"new-{i}")
        providers.register_provider(old)

        barrier = threading.Barrier(2)
        results: list[bool] = []
        errors: list[Exception] = []

        def _unregister(expected_prof=old):
            try:
                barrier.wait(timeout=5)
                results.append(providers.unregister_provider(name, expected=expected_prof))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def _replace(replacement_prof=new):
            try:
                barrier.wait(timeout=5)
                providers.register_provider(replacement_prof)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=_unregister)
        t2 = threading.Thread(target=_replace)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        assert errors == []
        assert len(results) == 1
        # Regardless of ordering, *new* must ALWAYS remain registered and never be deleted
        # by unregister_provider(expected=old).
        assert providers.get_provider_profile(name) is new
        assert providers.list_providers() == [new]
        assert providers.unregister_provider(name, expected=new) is True

    # Same-name race inside a _HomeLayer.
    layer = providers._HomeLayer()
    for i in range(40):
        old = _profile(name, f"hl-old-{i}")
        new = _profile(name, f"hl-new-{i}")
        tok = providers._REGISTRATION_TARGET.set(layer)
        try:
            providers.register_provider(old)
        finally:
            providers._REGISTRATION_TARGET.reset(tok)

        barrier = threading.Barrier(2)
        errors: list[Exception] = []

        def _hl_unregister(expected_prof=old):
            t = providers._REGISTRATION_TARGET.set(layer)
            try:
                barrier.wait(timeout=5)
                providers.unregister_provider(name, expected=expected_prof)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                providers._REGISTRATION_TARGET.reset(t)

        def _hl_replace(replacement_prof=new):
            t = providers._REGISTRATION_TARGET.set(layer)
            try:
                barrier.wait(timeout=5)
                providers.register_provider(replacement_prof)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                providers._REGISTRATION_TARGET.reset(t)

        t1 = threading.Thread(target=_hl_unregister)
        t2 = threading.Thread(target=_hl_replace)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        assert errors == []
        assert layer.registry.get(name) is new
        tok = providers._REGISTRATION_TARGET.set(layer)
        try:
            assert providers.unregister_provider(name, expected=new) is True
        finally:
            providers._REGISTRATION_TARGET.reset(tok)


def test_stale_auth_mirror_cleanup_does_not_wipe_concurrent_replacement():
    from hermes_cli import auth, auth_plugin_providers

    _reset_registry()
    name = "test-gen-mirror"
    v1 = ProviderProfile(
        name=name,
        aliases=("gm-old",),
        display_name="GM V1",
        auth_type="oauth_external",
        base_url="https://v1.example.invalid/v1",
    )
    v2 = ProviderProfile(
        name=name,
        aliases=("gm-new",),
        display_name="GM V2",
        auth_type="oauth_external",
        base_url="https://v2.example.invalid/v1",
    )
    try:
        providers.register_provider(v1)
        auth_plugin_providers.sync_plugin_provider_registry()
        stale_gen = providers.registry_generation()

        # Simulate a concurrent replacement completing before stale unregister cleanup runs.
        providers.register_provider(v2)
        auth_plugin_providers.sync_plugin_provider_registry()

        providers._reconcile_auth_registry_after_unregister(
            name,
            removed_aliases=("gm-old",),
            restored_bundled=None,
            expected_gen=stale_gen,
        )

        # Live replacement must stay mirrored; only the stale alias not claimed by v2 is pruned.
        assert name in auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS
        assert dict.get(auth.PROVIDER_REGISTRY, name) is not None
        assert dict.get(auth.PROVIDER_REGISTRY, "gm-old") is None
        assert providers.get_provider_profile(name) is v2
    finally:
        providers.unregister_provider(name, expected=v2)
        for k in (name, "gm-old", "gm-new"):
            dict.pop(auth.PROVIDER_REGISTRY, k, None)
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(name)


def test_direct_auth_sync_stale_snapshot_cannot_revert_replacement(monkeypatch):
    """A paused lazy/direct auth-mirror sync must retry instead of reverting PROVIDER_REGISTRY."""
    import threading
    from hermes_cli import auth, auth_plugin_providers

    _reset_registry()
    name = "test-stale-sync-race"
    old = ProviderProfile(
        name=name,
        aliases=("ssr-old",),
        display_name="SSR Old",
        auth_type="oauth_external",
        base_url="https://old.example.invalid/v1",
    )
    new = ProviderProfile(
        name=name,
        aliases=("ssr-new",),
        display_name="SSR New",
        auth_type="oauth_external",
        base_url="https://new.example.invalid/v1",
    )

    paused = threading.Event()
    resume = threading.Event()
    real_profile_row = auth_plugin_providers._profile_row
    paused_once = False

    def _pausing_profile_row(pp):
        nonlocal paused_once
        row = real_profile_row(pp)
        if pp is old and not paused_once:
            paused_once = True
            paused.set()
            assert resume.wait(timeout=5.0)
        return row

    try:
        # Register *old* while discovery is suppressed so it isn't mirrored yet;
        # registry_lookup() will then take the real lazy/direct sync path.
        providers._discovered = False
        providers.register_provider(old)
        providers._discovered = True
        assert dict.get(auth.PROVIDER_REGISTRY, name) is None

        monkeypatch.setattr(auth_plugin_providers, "_profile_row", _pausing_profile_row)

        errors: list[Exception] = []
        lookup_result: list[object] = []

        def _lazy_reader():
            try:
                lookup_result.append(auth_plugin_providers.registry_lookup(name))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        reader = threading.Thread(target=_lazy_reader)
        reader.start()
        assert paused.wait(timeout=5.0)

        # While the reader holds a stale snapshot of *old*, unregister *old* and register *new*.
        assert providers.unregister_provider(name, expected=old) is True
        providers.register_provider(new)
        assert auth.PROVIDER_REGISTRY[name].inference_base_url == "https://new.example.invalid/v1"

        # Resume the paused reader: it must detect the generation/identity change,
        # never publish *old*, and retry cleanly.
        resume.set()
        reader.join(timeout=5.0)
        assert not reader.is_alive()
        assert errors == []
        assert providers.get_provider_profile(name) is new
        assert auth.PROVIDER_REGISTRY[name].inference_base_url == "https://new.example.invalid/v1"
        assert dict.get(auth.PROVIDER_REGISTRY, "ssr-old") is None
        assert dict.get(auth.PROVIDER_REGISTRY, "ssr-new") is not None
        assert lookup_result and lookup_result[0].inference_base_url == "https://new.example.invalid/v1"

        # A stale direct register_plugin_provider(old) call must also refuse to overwrite *new*.
        auth_plugin_providers.register_plugin_provider(old)
        assert auth.PROVIDER_REGISTRY[name].inference_base_url == "https://new.example.invalid/v1"
    finally:
        resume.set()
        providers.unregister_provider(name, expected=new)
        providers.unregister_provider(name, expected=old)
        for k in (name, "ssr-old", "ssr-new"):
            dict.pop(auth.PROVIDER_REGISTRY, k, None)
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(name)


def test_direct_mirror_aliases_stale_race_cannot_resurrect_retired_alias(monkeypatch):
    """A paused direct mirror_aliases(old_row, old) call must refuse stale/replaced/unregistered state."""
    import threading
    from hermes_cli import auth, auth_plugin_providers

    _reset_registry()
    name = "test-stale-alias-race"
    old_alias = "mar-retired"
    new_alias = "mar-current"
    old = ProviderProfile(
        name=name,
        aliases=(old_alias,),
        display_name="MAR Old",
        auth_type="oauth_external",
        base_url="https://old.example.invalid/v1",
    )
    new = ProviderProfile(
        name=name,
        aliases=(new_alias,),
        display_name="MAR New",
        auth_type="oauth_external",
        base_url="https://new.example.invalid/v1",
    )

    paused = threading.Event()
    resume = threading.Event()
    real_lock_fn = auth_plugin_providers._auth_mirror_lock
    worker_ident: list[int] = []
    errors: list[Exception] = []

    def _pausing_lock_fn():
        if worker_ident and threading.get_ident() == worker_ident[0]:
            paused.set()
            assert resume.wait(timeout=5.0)
        return real_lock_fn()

    try:
        providers.register_provider(old)
        auth_plugin_providers.sync_plugin_provider_registry()
        old_row = auth.PROVIDER_REGISTRY[name]
        assert auth.PROVIDER_REGISTRY[old_alias].inference_base_url == "https://old.example.invalid/v1"

        monkeypatch.setattr(auth_plugin_providers, "_auth_mirror_lock", _pausing_lock_fn)

        def _stale_alias_publisher():
            worker_ident.append(threading.get_ident())
            try:
                auth_plugin_providers.mirror_aliases(old_row, old)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        worker = threading.Thread(target=_stale_alias_publisher)
        worker.start()
        assert paused.wait(timeout=5.0)

        # While the worker holds stale (old_row, old), unregister *old* and register *new*.
        assert providers.unregister_provider(name, expected=old) is True
        providers.register_provider(new)
        assert auth.PROVIDER_REGISTRY.get(old_alias) is None
        new_row = auth.PROVIDER_REGISTRY[name]
        assert new_row.inference_base_url == "https://new.example.invalid/v1"

        # Resuming the stale mirror_aliases call must NOT resurrect the retired alias.
        resume.set()
        worker.join(timeout=5.0)
        assert not worker.is_alive()
        assert errors == []
        assert auth.PROVIDER_REGISTRY.get(old_alias) is None
        assert auth_plugin_providers.registry_lookup(old_alias) is None
        assert providers.get_provider_profile(name) is new
        assert auth.PROVIDER_REGISTRY[name].inference_base_url == "https://new.example.invalid/v1"
        assert auth.PROVIDER_REGISTRY[new_alias].inference_base_url == "https://new.example.invalid/v1"

        # Mismatched row for the live profile must also be refused; matching row succeeds.
        dict.pop(auth.PROVIDER_REGISTRY, new_alias, None)
        auth_plugin_providers.mirror_aliases(old_row, new)
        assert auth.PROVIDER_REGISTRY.get(new_alias) is None
        auth_plugin_providers.mirror_aliases(new_row, new)
        assert auth.PROVIDER_REGISTRY[new_alias].inference_base_url == "https://new.example.invalid/v1"

        # After unregistering with no replacement, mirror_aliases must refuse publication.
        assert providers.unregister_provider(name, expected=new) is True
        auth_plugin_providers.mirror_aliases(new_row, new)
        assert auth.PROVIDER_REGISTRY.get(new_alias) is None
    finally:
        resume.set()
        providers.unregister_provider(name, expected=new)
        providers.unregister_provider(name, expected=old)
        for k in (name, old_alias, new_alias):
            dict.pop(auth.PROVIDER_REGISTRY, k, None)
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(name)


def test_direct_register_plugin_provider_gap_race_cannot_poison_replacement(monkeypatch):
    """A paused register_plugin_provider(old) resuming in the unregister/re-register gap must refuse publication."""
    import threading
    from hermes_cli import auth, auth_plugin_providers

    _reset_registry()
    name = "test-rpp-gap-race"
    old_alias = "rpp-gap-retired"
    new_alias = "rpp-gap-current"
    old = ProviderProfile(
        name=name,
        aliases=(old_alias,),
        display_name="RPP Old",
        auth_type="oauth_external",
        base_url="https://old.example.invalid/v1",
    )
    new = ProviderProfile(
        name=name,
        aliases=(new_alias,),
        display_name="RPP New",
        auth_type="oauth_external",
        base_url="https://new.example.invalid/v1",
    )
    unregistered = ProviderProfile(
        name="test-rpp-never-registered",
        aliases=("rpp-never-alias",),
        display_name="RPP Never",
        auth_type="oauth_external",
        base_url="https://never.example.invalid/v1",
    )

    paused = threading.Event()
    resume = threading.Event()
    real_lock_fn = auth_plugin_providers._auth_mirror_lock
    worker_ident: list[int] = []
    errors: list[Exception] = []

    def _pausing_lock_fn():
        if worker_ident and threading.get_ident() == worker_ident[0]:
            paused.set()
            assert resume.wait(timeout=5.0)
        return real_lock_fn()

    try:
        providers.register_provider(old)
        auth_plugin_providers.sync_plugin_provider_registry()
        assert auth_plugin_providers.registry_lookup(old_alias).inference_base_url == old.base_url

        monkeypatch.setattr(auth_plugin_providers, "_auth_mirror_lock", _pausing_lock_fn)

        def _stale_publisher():
            worker_ident.append(threading.get_ident())
            try:
                auth_plugin_providers.register_plugin_provider(old)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        worker = threading.Thread(target=_stale_publisher)
        worker.start()
        assert paused.wait(timeout=5.0)

        # Complete unregister_provider(old) BEFORE resuming the stale register_plugin_provider(old) call.
        assert providers.unregister_provider(name, expected=old) is True
        assert auth_plugin_providers.registry_lookup(old_alias) is None

        # Resume stale publisher during the unregistered gap: must NOT insert raw rows or aliases.
        resume.set()
        worker.join(timeout=5.0)
        assert not worker.is_alive()
        assert errors == []
        assert dict.get(auth.PROVIDER_REGISTRY, name) is None
        assert dict.get(auth.PROVIDER_REGISTRY, old_alias) is None
        assert name not in auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS

        # Register the replacement profile *new* and verify it is not poisoned by the stale call.
        providers.register_provider(new)
        assert providers.get_provider_profile(name) is new
        assert providers.get_provider_profile(old_alias) is None
        canonical_row = auth_plugin_providers.registry_lookup(name)
        new_alias_row = auth_plugin_providers.registry_lookup(new_alias)
        assert canonical_row is not None and canonical_row.inference_base_url == new.base_url
        assert new_alias_row is not None and new_alias_row.inference_base_url == new.base_url
        assert auth_plugin_providers.registry_lookup(old_alias) is None

        # Unregistered standalone profile is also refused, while live registered profile still publishes.
        auth_plugin_providers.register_plugin_provider(unregistered)
        assert dict.get(auth.PROVIDER_REGISTRY, unregistered.name) is None
        assert dict.get(auth.PROVIDER_REGISTRY, "rpp-never-alias") is None

        dict.pop(auth.PROVIDER_REGISTRY, name, None)
        dict.pop(auth.PROVIDER_REGISTRY, new_alias, None)
        auth_plugin_providers.register_plugin_provider(new)
        assert auth.PROVIDER_REGISTRY[name].inference_base_url == new.base_url
        assert auth.PROVIDER_REGISTRY[new_alias].inference_base_url == new.base_url
    finally:
        resume.set()
        providers.unregister_provider(name, expected=new)
        providers.unregister_provider(name, expected=old)
        for k in (name, old_alias, new_alias, unregistered.name, "rpp-never-alias"):
            dict.pop(auth.PROVIDER_REGISTRY, k, None)
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(name)
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(unregistered.name)


def test_bundled_restore_keeps_newer_alias_claimant_in_both_views(tmp_path, monkeypatch):
    from hermes_cli import auth, auth_plugin_providers as mirror

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for attr in ("_REGISTRY", "_ALIASES", "_SOURCES", "_BUNDLED", "_HOME_LAYERS", "_OWNED_MIRROR_ALIASES"):
        monkeypatch.setattr(providers, attr, {})
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    monkeypatch.setattr(providers, "_discovered", True)
    monkeypatch.setattr(mirror, "PLUGIN_MIRRORED_PROVIDERS", set())
    monkeypatch.setattr(auth, "PROVIDER_REGISTRY", mirror.HomeScopedRegistry())

    bundled = ProviderProfile(name="review-a", aliases=("review-shared",), display_name="A",
                              auth_type="oauth_external", base_url="https://a.invalid/v1")
    override = ProviderProfile(name="review-a", aliases=("review-new",), display_name="A",
                               auth_type="oauth_external", base_url="https://o.invalid/v1")
    other = ProviderProfile(name="review-b", aliases=("review-shared",), display_name="B",
                            auth_type="oauth_external", base_url="https://b.invalid/v1")
    token = providers._BUNDLED_IMPORT.set(True)
    monkeypatch.setattr(providers, "_current_source", "bundled")
    try:
        providers.register_provider(bundled)
    finally:
        providers._BUNDLED_IMPORT.reset(token)
    monkeypatch.setattr(providers, "_current_source", "user")
    providers.register_provider(override)
    providers.register_provider(other)
    assert providers.get_provider_profile("review-shared") is other
    assert auth.PROVIDER_REGISTRY.get("review-shared").id == "review-b"

    assert providers.unregister_provider("review-a", expected=override) is True
    assert providers.get_provider_profile("review-a") is bundled
    assert providers.get_provider_profile("review-new") is None
    assert providers.get_provider_profile("review-shared") is other
    assert auth.PROVIDER_REGISTRY.get("review-shared").id == "review-b"

    # Unclaimed-alias control: removing a provider whose bundled alias nobody took restores it.
    solo = ProviderProfile(name="review-c", aliases=("review-solo",), display_name="C",
                           auth_type="oauth_external", base_url="https://c.invalid/v1")
    solo_override = ProviderProfile(name="review-c", aliases=("review-c2",), display_name="C",
                                    auth_type="oauth_external", base_url="https://c2.invalid/v1")
    token = providers._BUNDLED_IMPORT.set(True)
    monkeypatch.setattr(providers, "_current_source", "bundled")
    try:
        providers.register_provider(solo)
    finally:
        providers._BUNDLED_IMPORT.reset(token)
    monkeypatch.setattr(providers, "_current_source", "user")
    providers.register_provider(solo_override)
    assert providers.unregister_provider("review-c", expected=solo_override) is True
    assert providers.get_provider_profile("review-solo") is solo


def test_discovered_home_profile_retires_without_import_staging_target(tmp_path, monkeypatch):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home = tmp_path / "home"
    plugin = home / "plugins" / "model-providers" / "review-local"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(
        "from providers import register_provider\n"
        "from providers.base import ProviderProfile\n"
        "PROFILE = ProviderProfile(name='review-local', aliases=('review-local-alias',),"
        " display_name='Review Local', auth_type='oauth_external', base_url='https://review.invalid/v1')\n"
        "register_provider(PROFILE)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(providers, "_HOME_LAYERS", {})
    token = set_hermes_home_override(home)
    try:
        profile = providers.get_provider_profile("review-local")
        assert profile is not None
        assert providers.get_provider_profile("review-local-alias") is profile
        assert providers._REGISTRATION_TARGET.get() is None
        assert providers.unregister_provider("review-local", expected=profile) is True
        assert providers.get_provider_profile("review-local") is None
        assert providers.get_provider_profile("review-local-alias") is None
        # A stale identity cannot retire a replacement.
        replacement = _profile("review-local", "review-local-alias")
        providers.register_provider(replacement)
        assert providers.unregister_provider("review-local", expected=profile) is False
        assert providers.get_provider_profile("review-local") is replacement or providers.get_provider_profile("review-local") is not None
    finally:
        reset_hermes_home_override(token)
