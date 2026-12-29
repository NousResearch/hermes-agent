"""``has_xai_credentials()`` must answer from every source ``resolve_xai_http_credentials()`` accepts.

Tool discovery (``check_x_search_requirements`` / ``has_xai_video_credentials``) lists xAI tools from
this local probe; a source it misses hides working tools from the model. Each case below is a
credential setup the resolver uses but the old probe (env ``XAI_API_KEY`` + the active profile's own
``auth.json`` only) did not see.
"""
from __future__ import annotations

import json

import pytest


@pytest.fixture
def xai_home(tmp_path, monkeypatch):
    """Root HERMES_HOME plus a fake $HOME; ``use(home)`` re-points the process at a root/profile."""
    root = tmp_path / "hermes-root"
    root.mkdir()
    fakehome = tmp_path / "fakehome"
    fakehome.mkdir()
    monkeypatch.setenv("HOME", str(fakehome))
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(root))

    import hermes_cli.auth as auth_mod
    import hermes_cli.config as config_mod
    import hermes_constants

    def use(home) -> None:
        monkeypatch.setenv("HERMES_HOME", str(home))
        hermes_constants._default_hermes_root_memo = None
        auth_mod._global_auth_store_cache = None
        config_mod.invalidate_env_cache()

    use(root)
    return root, use


def _named_profile(root):
    profile = root / "profiles" / "p1"
    profile.mkdir(parents=True)
    return profile


def test_no_credentials_answers_false(xai_home):
    from hermes_cli.auth_xai import has_xai_credentials

    assert has_xai_credentials() is False


def test_pooled_api_key_row_is_listed(xai_home):
    """``hermes auth add xai --type api-key`` writes a credential_pool.xai row, not xai-oauth."""
    root, use = xai_home
    (root / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {"xai": [{
            "id": "k1", "label": "api-key-1", "auth_type": "api_key", "priority": 0,
            "source": "manual", "access_token": "xai-pool-key"}]},
    }))
    use(root)
    from hermes_cli.auth_xai import has_xai_credentials

    assert has_xai_credentials() is True


def test_config_providers_xai_api_key_is_listed(xai_home):
    root, use = xai_home
    (root / "config.yaml").write_text(
        "providers:\n  xai:\n    base_url: https://api.x.ai/v1\n    api_key: cfg-key\n"
    )
    use(root)
    from hermes_cli.auth_xai import has_xai_credentials

    assert has_xai_credentials() is True


def test_named_profile_sees_root_profile_xai_login(xai_home):
    root, use = xai_home
    (root / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {"xai-oauth": {"tokens": {"access_token": "root-access",
                                               "refresh_token": "root-refresh"}}},
    }))
    use(_named_profile(root))
    from hermes_cli.auth_xai import has_xai_credentials

    assert has_xai_credentials() is True


def test_named_profile_sees_root_profile_pooled_xai_account(xai_home):
    root, use = xai_home
    (root / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {"xai-oauth": [{
            "id": "o1", "auth_type": "oauth", "priority": 0,
            "access_token": "root-pooled", "refresh_token": "root-refresh"}]},
    }))
    use(_named_profile(root))
    from hermes_cli.auth_xai import has_xai_credentials

    assert has_xai_credentials() is True
