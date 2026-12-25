"""Generic core seams a provider plugin declares instead of core naming the provider: callback paste
parsing, plugin-declared secret env names, single-use refresh grants, subject keys, DEAD-row refresh
status, ``hermes model`` sign-in args, CLI disconnect delegation and the default-model helper."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest

import hermes_cli.auth
import hermes_cli.auth_plugin_providers
import providers
from hermes_cli import auth_oauth_pkce_plugin as pkce
from hermes_cli.auth_constants import AuthError
from providers import register_provider
from providers.base import ProviderProfile


def _register(request, profile: ProviderProfile) -> ProviderProfile:
    register_provider(profile)
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(profile.name, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(profile.name, None),
        hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(profile.name),
    ))
    return profile


def _session(grants: list[dict[str, str]]) -> pkce.PKCELoopbackSession:
    def token_request(grant: dict[str, str]) -> dict[str, Any]:
        grants.append(dict(grant))
        return {"access_token": "at-new", "refresh_token": "rt-new", "expires_in": 3600}

    cfg = pkce.OAuthPKCEConfig(
        client_id="cid", authorize_url="https://accounts.example.invalid/authorize",
        token_url="https://accounts.example.invalid/token", token_request=token_request)
    return pkce.PKCELoopbackSession.start("example-pkce", cfg)


# --- 1. One callback parser; URL-shaped pastes without code/error are rejected -------------------

@pytest.mark.parametrize("pasted", [
    "https://host/cb",
    "http://127.0.0.1:8080/oauth2callback",
    "http://127.0.0.1:8080/oauth2callback?state=abc",
    "  '<https://host/cb?foo=bar>'  ",
])
def test_submit_code_rejects_url_shaped_paste_without_code(pasted):
    grants: list[dict[str, str]] = []
    session = _session(grants)
    with pytest.raises(AuthError) as exc:
        session.submit_code(pasted)
    assert exc.value.code == "oauth_invalid_callback_url"
    assert grants == []  # the URL never reached the token endpoint as a bare code


def test_submit_code_exchanges_callback_url_and_bare_code_through_the_shared_parser():
    grants: list[dict[str, str]] = []
    session = _session(grants)
    session.submit_code(f"{session.redirect_uri}?code=4%2F0abc&state={session._state}")
    assert grants[-1]["code"] == "4/0abc"

    bare = _session(grants)
    bare.submit_code("4/0bare-code")
    assert grants[-1]["code"] == "4/0bare-code"

    forged = _session(grants)
    with pytest.raises(AuthError) as exc:
        forged.submit_code(f"{forged.redirect_uri}?code=x&state=not-the-state")
    assert exc.value.code == "oauth_state_mismatch"
    assert len(grants) == 2


# --- 2. Secret env names come from registered profiles, not a hardcoded list ---------------------

def test_generic_oauth_env_names_are_not_stripped_by_default():
    from terminal_backends.local import _filter_secret_env, hermes_subprocess_env

    names = ("GOOGLE_OAUTH_ACCESS_TOKEN", "USER_OAUTH_ACCESS_TOKEN", "GOOGLE_OAUTH_CLIENT_SECRET")
    env = {name: "user-value" for name in names}
    out: dict[str, str] = {}
    _filter_secret_env(env, out, unwrap_force=False)
    assert {n: out.get(n) for n in names} == env
    scrubbed = hermes_subprocess_env(inherit_credentials=True, base_env=dict(env))
    assert {n: scrubbed.get(n) for n in names} == env


def test_profile_declared_secret_env_vars_are_stripped(request):
    from terminal_backends.local import _filter_secret_env, _sanitize_subprocess_env, hermes_subprocess_env
    from terminal_backends.local_env_policy import _plugin_terminal_env_strip_keys

    _register(request, ProviderProfile(name="test-secret-env-plugin", auth_type="oauth_external",
                                       secret_env_vars=("MY_PLUGIN_SECRET",)))
    env = {"MY_PLUGIN_SECRET": "s3cret", "UNRELATED_VAR": "keep"}
    out: dict[str, str] = {}
    _filter_secret_env(env, out, unwrap_force=False, plugin_strip=_plugin_terminal_env_strip_keys())
    assert "MY_PLUGIN_SECRET" not in out and out["UNRELATED_VAR"] == "keep"
    assert "MY_PLUGIN_SECRET" not in _sanitize_subprocess_env(dict(env))
    scrubbed = hermes_subprocess_env(inherit_credentials=True, base_env=dict(env))
    assert "MY_PLUGIN_SECRET" not in scrubbed and scrubbed["UNRELATED_VAR"] == "keep"


# --- 3. single_use_refresh_token / subject_extra_keys ------------------------------------------

def test_single_use_refresh_grants_is_profile_declared(request):
    from hermes_cli.auth_oauth_grants import SINGLE_USE_REFRESH_POOL_PROVIDERS, uses_single_use_refresh_grants

    for builtin in ("anthropic", "openai-codex", "xai-oauth", "nous"):
        assert builtin in SINGLE_USE_REFRESH_POOL_PROVIDERS
        assert uses_single_use_refresh_grants(builtin) is True
    assert "openai" not in SINGLE_USE_REFRESH_POOL_PROVIDERS  # static API keys are safe to share
    _register(request, ProviderProfile(name="test-rotating-plugin", auth_type="oauth_external",
                                       single_use_refresh_token=True))
    _register(request, ProviderProfile(name="test-reusable-plugin", auth_type="oauth_external"))
    assert uses_single_use_refresh_grants("test-rotating-plugin") is True
    assert uses_single_use_refresh_grants("test-reusable-plugin") is False
    assert uses_single_use_refresh_grants("no-such-provider") is False


def _source_only_plugin_clone(monkeypatch, tmp_path, slug, init_source):
    """A clone whose auth.json holds one *slug* OAuth grant, with *slug*'s plugin only in the source."""
    import json

    import hermes_constants

    active, source, clone = (tmp_path / n for n in ("active", "source", "clone"))
    plugin = source / "plugins" / "model-providers" / "source-only-plugin"
    for d in (active, plugin, clone):
        d.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: source-only-plugin\nkind: model-provider\nversion: 1.0.0\n")
    (plugin / "__init__.py").write_text(init_source)
    monkeypatch.setenv("HERMES_HOME", str(active))
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    row = {"id": "r1", "auth_type": "oauth", "source": "manual:hermes_pkce", "access_token": "at", "refresh_token": "rt"}
    (clone / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {slug: [row]}}))
    return source, clone


@pytest.mark.parametrize("single_use", [True, False], ids=["single-use", "reusable"])
def test_clone_strip_reads_single_use_declaration_from_the_source_profile(monkeypatch, tmp_path, single_use):
    """A plugin installed only in the clone SOURCE decides whether its grant is stripped from the
    clone (stripped iff it declares ``single_use_refresh_token``), and reading it never adds the
    plugin to the active home."""
    import json

    from hermes_cli.auth_oauth_grants import strip_cloned_single_use_oauth_grants, uses_single_use_refresh_grants

    slug = f"test-source-only-{'rotating' if single_use else 'reusable'}"
    source, clone = _source_only_plugin_clone(monkeypatch, tmp_path, slug, (
        "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
        f"register_provider(ProviderProfile(name={slug!r}, auth_type='oauth_external', "
        f"single_use_refresh_token={single_use!r}))\n"))

    summary = strip_cloned_single_use_oauth_grants(clone, source_profile_dir=source)

    pool = json.loads((clone / "auth.json").read_text())["credential_pool"]
    assert summary["pool"] == ([slug] if single_use else [])
    assert (slug in pool) is not single_use
    assert uses_single_use_refresh_grants(slug) is False  # the active home never gained the plugin
    assert providers.get_provider_profile(slug) is None


def test_clone_strip_fails_closed_when_the_source_only_plugin_cannot_import(monkeypatch, tmp_path):
    """A source-only plugin whose import raises declares nothing: its cloned grant may be single-use,
    so it is stripped rather than forked."""
    import json

    from hermes_cli.auth_oauth_grants import strip_cloned_single_use_oauth_grants

    slug = "test-source-only-broken"
    source, clone = _source_only_plugin_clone(monkeypatch, tmp_path, slug, "def broken(:\n")

    summary = strip_cloned_single_use_oauth_grants(clone, source_profile_dir=source)

    assert summary["pool"] == [slug]
    assert slug not in json.loads((clone / "auth.json").read_text())["credential_pool"]


def test_clone_strip_keeps_grants_of_providers_without_a_profile(monkeypatch, tmp_path):
    """A pool with no provider profile while every plugin loaded (a built-in OAuth pool) is not
    declared single-use, so its cloned grant survives."""
    import json

    from hermes_cli.auth_oauth_grants import strip_cloned_single_use_oauth_grants

    slug = "test-profileless-oauth"
    source, clone = _source_only_plugin_clone(monkeypatch, tmp_path, slug, "")

    assert strip_cloned_single_use_oauth_grants(clone, source_profile_dir=source)["pool"] == []
    assert slug in json.loads((clone / "auth.json").read_text())["credential_pool"]


def test_targeted_logout_matches_declared_subject_extra_keys(monkeypatch, tmp_path):
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    base: dict[str, Any] = dict(client_id="cid", authorize_url="https://accounts.example.invalid/authorize",
                token_url="https://accounts.example.invalid/token")
    provider = "test-subject-keys"
    pool = load_pool(provider)
    for idx, (row_id, extra) in enumerate((("a1", {"acct_sub": "S-1"}), ("b2", {"sub": "S-2"}))):
        pool.add_entry(PooledCredential(provider=provider, id=row_id, label=row_id, auth_type=AUTH_TYPE_OAUTH,
                                        priority=idx, source=pkce.POOL_SOURCE, access_token=f"at-{row_id}",
                                        extra=extra))
    default_handler = pkce.pkce_auth_handler(pkce.OAuthPKCEConfig(**base))
    with pytest.raises(AuthError):  # an undeclared extra key is not a subject
        default_handler("logout", SimpleNamespace(provider=provider, sub="S-1"))
    custom = pkce.pkce_auth_handler(pkce.OAuthPKCEConfig(**base, subject_extra_keys=("sub", "acct_sub")))
    assert custom("logout", SimpleNamespace(provider=provider, sub="S-1")) is True
    assert [e.id for e in load_pool(provider).entries()] == ["b2"]


def test_plugin_single_use_first_add_in_named_profile_lands_in_the_profile(monkeypatch, tmp_path, request):
    """A plugin declaring ``single_use_refresh_token`` gets the same profile-scoped first login as the
    built-in single-use providers: with no rows in the profile or root, ``add_entry`` keeps the row in
    the profile store instead of sending it to the update-only root merge, which drops it."""
    import json

    import hermes_constants
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from hermes_cli.profiles import create_profile

    def use(home):
        monkeypatch.setenv("HERMES_HOME", str(home))
        hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
        hermes_cli.auth._global_auth_store_cache = None
        hermes_cli.auth._oauth_heal_clean_marks.clear()

    root = tmp_path / "hermes-root"
    root.mkdir()
    (tmp_path / "fakehome").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    slug = "test-single-use-plugin"
    _register(request, ProviderProfile(name=slug, auth_type="oauth_external", single_use_refresh_token=True))
    root_file = root / "auth.json"
    root_file.write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {}}))
    use(root)
    kid = create_profile("kid")
    root_before = root_file.read_bytes()

    use(kid)
    load_pool(slug).add_entry(PooledCredential(
        provider=slug, id="fresh1", label="mine", auth_type=AUTH_TYPE_OAUTH, priority=0,
        source=pkce.POOL_SOURCE, access_token="at-fresh", refresh_token="rt-fresh"))

    assert [e.id for e in load_pool(slug).entries()] == ["fresh1"]
    assert [r["id"] for r in json.loads((kid / "auth.json").read_text())["credential_pool"][slug]] == ["fresh1"]
    assert root_file.read_bytes() == root_before


# --- 4. DEAD rows never count as refreshable -----------------------------------------------------

@pytest.mark.parametrize("dead", [False, True])
def test_expired_row_needs_refresh_only_when_not_dead(monkeypatch, tmp_path, request, dead):
    from agent.credential_pool import AUTH_TYPE_OAUTH, STATUS_DEAD, PooledCredential, load_pool
    from hermes_cli.auth import PROVIDER_REGISTRY, get_auth_status, mark_provider_active_if_unset
    from hermes_cli.main import _auth_store_logged_in

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    slug = "test-dead-row-plugin"
    _register(request, ProviderProfile(name=slug, auth_type="oauth_external",
                                       base_url="https://api.example.invalid/v1",
                                       refresh_credential=lambda entry: {"access_token": "at"}))
    load_pool(slug).add_entry(PooledCredential(
        provider=slug, id="exp01", label="u", auth_type=AUTH_TYPE_OAUTH, priority=0, source=pkce.POOL_SOURCE,
        access_token="at-expired", refresh_token="rt-revoked" if dead else "rt-valid",
        expires_at_ms=int((time.time() - 3600) * 1000),
        last_status=STATUS_DEAD if dead else None, last_status_at=time.time() if dead else None))
    mark_provider_active_if_unset(slug)

    status = get_auth_status(slug)
    assert status["logged_in"] is False
    assert status["needs_refresh"] is (not dead)
    # A DEAD row does not skip first-run setup; a refreshable one counts as configured.
    assert _auth_store_logged_in(home / "auth.json", PROVIDER_REGISTRY, strict_profile_scope=False) is (not dead)


# --- 5. `hermes model` plugin sign-in uses `auth add` defaults; Ctrl+C propagates -----------------

def _model_flow_env(monkeypatch, dispatch):
    from hermes_cli import auth_plugin_providers, model_setup_flows

    monkeypatch.setattr(hermes_cli.auth, "get_auth_status", lambda _p: {"logged_in": False})
    monkeypatch.setattr(auth_plugin_providers, "plugin_missing_auth_handler_error", lambda *_a: None)
    monkeypatch.setattr(auth_plugin_providers, "plugin_auth_handler", lambda _p: object())
    monkeypatch.setattr(auth_plugin_providers, "dispatch_plugin_auth", dispatch)
    return model_setup_flows


def test_model_flow_sign_in_uses_auth_add_parser_defaults(monkeypatch):
    seen: list[Any] = []
    flows = _model_flow_env(monkeypatch, lambda action, args, provider: seen.append((action, args, provider)) or True)
    assert flows._plugin_flow_oauth("example-oauth", SimpleNamespace(display_name="Example")) is None
    action, args, provider = seen[0]
    assert (action, provider, args.provider) == ("add", "example-oauth", "example-oauth")
    assert (args.timeout, args.no_browser, args.force_consent, args.auth_type) == (None, False, False, None)


@pytest.mark.parametrize("raised", [KeyboardInterrupt(), SystemExit(130)])
def test_model_flow_sign_in_lets_ctrl_c_propagate(monkeypatch, raised):
    def dispatch(*_a):
        raise raised

    flows = _model_flow_env(monkeypatch, dispatch)
    with pytest.raises(type(raised)):
        flows._plugin_flow_oauth("example-oauth", SimpleNamespace(display_name="Example"))


@pytest.mark.parametrize("refresh_succeeds", [True, False])
def test_model_flow_refreshes_existing_oauth_grant_before_sign_in(monkeypatch, request, refresh_succeeds):
    from agent.credential_pool import AUTH_TYPE_OAUTH, CredentialPool, PooledCredential, load_pool
    from hermes_cli.model_setup_flows import _plugin_flow_oauth

    slug = "test-model-refresh-plugin"
    base_url = "https://api.example.invalid/v1"
    calls = []

    def refresh(entry):
        calls.append("refresh")
        assert entry.refresh_token == "rt-existing"
        if refresh_succeeds:
            return {"access_token": "at-rotated", "expires_at_ms": int((time.time() + 3600) * 1000)}
        return None

    def sign_in(action, _args):
        calls.append(action)
        return True  # simulate a sign-in that the user did not complete

    profile = _register(request, ProviderProfile(
        name=slug, auth_type="oauth_external", base_url=base_url,
        refresh_credential=refresh, auth_handler=sign_in))
    load_pool(slug).add_entry(PooledCredential(
        provider=slug, id="old01", label="existing", auth_type=AUTH_TYPE_OAUTH,
        priority=0, source=pkce.POOL_SOURCE, access_token="at-expired",
        refresh_token="rt-existing", expires_at_ms=int((time.time() - 3600) * 1000)))
    status = hermes_cli.auth.get_auth_status(slug)
    assert (status["logged_in"], status["needs_refresh"]) == (False, True)

    select_calls = 0
    original_select = CredentialPool.select

    def count_select(self, **kwargs):
        nonlocal select_calls
        select_calls += 1
        return original_select(self, **kwargs)

    monkeypatch.setattr(CredentialPool, "select", count_select)
    result = _plugin_flow_oauth(slug, profile)

    # Reuse the pool selection after refresh; a second select could rotate credentials.
    assert select_calls == 1
    if refresh_succeeds:
        assert calls == ["refresh"]
        assert result == (base_url, "at-rotated")
        assert hermes_cli.auth.get_auth_status(slug)["logged_in"] is True
    else:
        assert calls == ["refresh", "add"]
        assert result is None


# --- 6. CLI disconnect delegates to ProviderProfile.disconnect_account -----------------------------

def test_cli_disconnect_delegates_to_profile_disconnect_account(monkeypatch, request, capsys):
    from hermes_cli import auth_commands

    calls: list[dict[str, Any]] = []
    _register(request, ProviderProfile(name="test-disconnect-plugin", auth_type="oauth_external",
                                       disconnect_account=lambda **kw: calls.append(kw) or {
                                           "revoked": True, "removed_pool_entries": 1}))
    monkeypatch.setattr(auth_commands, "dispatch_plugin_auth", lambda *_a: False)
    auth_commands.auth_disconnect_command(SimpleNamespace(provider="test-disconnect-plugin", sub="acct-1"))
    assert calls == [{"mode": "disconnect", "sub": "acct-1"}]
    assert "remote access revoked" in capsys.readouterr().out

    # Back-compat: an auth_handler that owns "disconnect" still wins.
    monkeypatch.setattr(auth_commands, "dispatch_plugin_auth", lambda *_a: True)
    auth_commands.auth_disconnect_command(SimpleNamespace(provider="test-disconnect-plugin", sub=None))
    assert len(calls) == 1


@pytest.mark.parametrize("outcome, expected", [
    ({"inherited_from_default": True, "removed_pool_entries": 1}, "inherited from the default profile"),
    ({"revoked": True, "removed_subs": [], "removed_pool_entries": 0}, "No stored credentials were removed"),
])
def test_cli_disconnect_refuses_results_that_removed_nothing(monkeypatch, request, capsys, outcome, expected):
    from hermes_cli import auth_commands

    _register(request, ProviderProfile(name="test-refused-disconnect", auth_type="oauth_external",
                                       disconnect_account=lambda **_kw: dict(outcome)))
    monkeypatch.setattr(auth_commands, "dispatch_plugin_auth", lambda *_a: False)
    with pytest.raises(SystemExit) as exc:
        auth_commands.auth_disconnect_command(SimpleNamespace(provider="test-refused-disconnect", sub=None))
    assert expected in str(exc.value.code)
    assert "Disconnected" not in capsys.readouterr().out


# --- 7. One default-model helper for both gateway runtime paths ---------------------------------

def test_default_model_helper_respects_explicit_model(monkeypatch):
    from gateway import run_turn_prepare
    from hermes_cli import models

    monkeypatch.setattr(models, "get_default_model_for_provider", lambda p: f"{p}-default")
    assert run_turn_prepare._default_model_if_unset("", {"provider": "px"}) == "px-default"
    assert run_turn_prepare._default_model_if_unset("chosen", {"provider": "px"}) == "chosen"
    assert run_turn_prepare._default_model_if_unset("", {}) == ""
