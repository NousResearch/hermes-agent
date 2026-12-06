"""A plugin provider profile keeps its own credential and endpoint env vars when models.dev lists the
same id under different names: the catalog entry adds names, it never retires Hermes's.
"""

import pytest

from agent.models_dev import ProviderInfo


@pytest.mark.parametrize("provider", ["deepinfra", "meta-ai"])
def test_models_dev_entry_adds_names_but_never_drops_the_profiles(monkeypatch, provider):
    import hermes_cli.providers as providers_mod

    profile = providers_mod._plugin_profile_pdef(provider)
    assert profile is not None and profile.api_key_env_vars and profile.base_url_env_var
    catalog = ProviderInfo(id=provider, name=provider, env=("CATALOG_ONLY_KEY",),
                           api="https://catalog.example/v1")
    monkeypatch.setattr(providers_mod, "_models_dev_info",
                        lambda canonical, allow_network=True: catalog if canonical == provider else None)

    pdef = providers_mod.get_provider(provider)

    assert pdef is not None and pdef.source == "models.dev"
    assert pdef.api_key_env_vars[0] == "CATALOG_ONLY_KEY"
    assert set(profile.api_key_env_vars) <= set(pdef.api_key_env_vars)
    assert pdef.base_url_env_var == profile.base_url_env_var
    # Every rung of the full resolver sees the same union.
    full = providers_mod.resolve_provider_full(provider, {}, [])
    assert full is not None and full.api_key_env_vars == pdef.api_key_env_vars
