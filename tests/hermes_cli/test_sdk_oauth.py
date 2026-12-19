"""`services.oauth`: Hermes signs in, refreshes and signs out an SDK plugin's declared OAuth client.

The identity provider and the API are answered at the httpx transport, so no socket opens; the browser
consent is the one stand-in for a person. Every token operation runs in the Hermes process, so in the
plugin host the plugin's process never holds a token.
"""

import argparse
import json
import os
import threading
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from hermes_cli import auth_oauth_pkce_plugin as pkce
from hermes_cli import plugins
from hermes_cli.auth import _is_expiring
from hermes_cli.main import _attach_plugin_cli_command
from hermes_cli.plugin_oauth import handle_auth_action, oauth_admission_problems
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools.calls import handle_function_call

CLIENT_ID = "tunes-client"
TOKEN_URL = "https://idp.example.com/token"


class Network:
    """The token endpoint (rotating refresh tokens) and the API, which refuses tokens in `rejected`."""

    def __init__(self) -> None:
        self.refresh_tokens: set[str] = set()
        self.rejected: set[str] = set()
        self.token_posts: list[dict[str, str]] = []
        self.api_tokens: list[str] = []
        self.issued = 0
        self.together: threading.Barrier | None = None

    def answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "idp.example.com":
            return self._token(parse_qs(request.content.decode()))
        token = request.headers.get("Authorization", "").removeprefix("Bearer ")
        self.api_tokens.append(token)
        if self.together is not None and token in self.rejected:
            self.together.wait(10)
        status = 401 if token in self.rejected else 200
        return httpx.Response(status, json={"path": request.url.path, "body": request.content.decode(),
                                            "auth": request.headers.get("Authorization")})

    def _token(self, form: dict[str, list[str]]) -> httpx.Response:
        fields = {key: values[0] for key, values in form.items()}
        self.token_posts.append(fields)
        if fields["grant_type"] == "refresh_token":
            if fields["refresh_token"] not in self.refresh_tokens:
                return httpx.Response(400, json={"error": "invalid_grant"})
            self.refresh_tokens.discard(fields["refresh_token"])
        self.issued += 1
        refresh = f"rt-{self.issued}"
        self.refresh_tokens.add(refresh)
        return httpx.Response(200, json={"access_token": f"at-{self.issued}", "refresh_token": refresh,
                                         "expires_in": 3600, "token_type": "Bearer"})


@pytest.fixture(params=["in_process", "host"])
def tunes(tmp_path, monkeypatch, request):
    """``start(store)`` loads the plugin, whose ``oauth:`` entry keeps its grant in *store*."""
    folder = tmp_path / "plugins" / "tunes"
    folder.mkdir(parents=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    monkeypatch.setenv("TUNES_CLIENT_ID", CLIENT_ID)
    (tmp_path / "config.yaml").write_text(f"plugins:\n  enabled: [tunes]\n  isolation: {request.param}\n")
    network = Network()
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda _, req: network.answer(req))

    def consent(provider, cfg, *, open_browser=True, **_):
        print(f"Open this URL to authorize Hermes with {provider}: {cfg.authorize_url}")
        exchange = {"grant_type": "authorization_code", "code": "consented",
                    "redirect_uri": "http://127.0.0.1/callback", "code_verifier": "verifier"}
        return pkce._post_token(provider, cfg, exchange, code="oauth_token_exchange_failed")

    monkeypatch.setattr(pkce, "login", consent)

    def start(store: str = "plugin"):
        (folder / "plugin.yaml").write_text(
            "name: tunes\nversion: 1.0.0\ndescription: Play music\nprovides_tools: [tunes_play]\n"
            "optional_env:\n  - name: TUNES_CLIENT_ID\n"
            "oauth:\n  - id: tunes\n    authorize_url: https://idp.example.com/authorize\n"
            f"    token_url: {TOKEN_URL}\n    scopes: [play]\n    client_id_env: TUNES_CLIENT_ID\n"
            f"    hosts: [api.example.com]\n    store: {store}\n")
        (folder / "__init__.py").write_text(_SOURCE)
        report = validate_plugin_dir(folder)
        assert report.ok and not report.warnings, [c for c in report.checks if not c[1]] + report.warnings
        plugins.discover_plugins(force=True)
        manager = plugins.get_plugin_manager()
        assert not manager.failed_loads()
        parser = argparse.ArgumentParser()
        _attach_plugin_cli_command(parser.add_subparsers(dest="command"), manager._cli_commands["tunes"])

        def cli(action: str) -> None:
            parsed = parser.parse_args(["tunes", action])
            parsed.func(parsed)

        pid = os.getpid() if request.param == "in_process" else manager._plugin_host().pid
        return network, cli, pid

    yield start
    plugins.get_plugin_manager().unload()


_SOURCE = """
import os
from hermes_sdk import CliArgument, OAuthError, Plugin, ToolCall

plugin = Plugin()

@plugin.cli_command('tunes', arguments=(CliArgument('action', choices=('login', 'status', 'logout')),))
def tunes(ctx, args):
    oauth = ctx.services.oauth
    if args['action'] == 'login':
        return oauth.sign_in('tunes', open_browser=False).state
    if args['action'] == 'logout':
        return str(oauth.sign_out('tunes'))
    return oauth.status('tunes').state

@plugin.tool
def tunes_play(call: ToolCall, song: str) -> dict:
    oauth = call.services.oauth
    try:
        answer = oauth.request('tunes', 'PUT', 'https://api.example.com/v1/play', content=song.encode(),
                               headers={'Content-Type': 'text/plain'})
    except OAuthError as error:
        return {'error': error.reason, 'state': oauth.status('tunes').state, 'pid': os.getpid()}
    return {'status': answer.status, 'body': answer.json(), 'state': oauth.status('tunes').state,
            'pid': os.getpid()}
"""


def _play(song: str = "song") -> dict:
    return json.loads(handle_function_call("tunes_play", {"song": song}))


def _home() -> Path:
    return Path(os.environ["HERMES_HOME"])


def _auth_json() -> dict:
    return json.loads((_home() / "auth.json").read_text())


def test_sdk_sign_in_renews_a_rejected_token_and_signs_out_in_the_owning_profile(tunes, capsys, tmp_path):
    network, cli, pid = tunes()
    assert _play() == {"error": "sign_in_required", "state": "signed_out", "pid": pid}

    cli("login")
    out = capsys.readouterr().out
    assert "https://idp.example.com/authorize" in out and out.endswith("signed_in\n")
    grant = _auth_json()["plugin_oauth"]["tunes:tunes"]
    assert grant["refresh_token"] == "rt-1" and network.token_posts[0]["client_id"] == CLIENT_ID

    other = tmp_path / "profiles" / "other"
    other.mkdir(parents=True)
    ambient = set_hermes_home_override(other)  # a caller in another profile still reaches the plugin's own
    try:
        cli("status")
    finally:
        reset_hermes_home_override(ambient)
    assert capsys.readouterr().out == "signed_in\n" and not (other / "auth.json").exists()

    network.rejected.add("at-1")  # revoked before its expiry
    played = _play("aria")
    assert played == {"status": 200, "body": {"path": "/v1/play", "body": "aria", "auth": "[REDACTED]"},
                      "state": "signed_in", "pid": pid}
    assert network.api_tokens == ["at-1", "at-2"] and [p["grant_type"] for p in network.token_posts] == [
        "authorization_code", "refresh_token"]
    assert _auth_json()["plugin_oauth"]["tunes:tunes"]["refresh_token"] == "rt-2"

    cli("logout")
    cli("status")
    assert capsys.readouterr().out == "True\nsigned_out\n"
    assert "tunes:tunes" not in _auth_json()["plugin_oauth"]
    assert _play() == {"error": "sign_in_required", "state": "signed_out", "pid": pid}
    assert len(network.api_tokens) == 2


def test_concurrent_rejections_refresh_once_and_a_revoked_grant_stops_the_network(tunes):
    network, cli, pid = tunes()
    cli("login")
    network.rejected.add("at-1")
    network.together = threading.Barrier(2)
    results: list[dict] = []
    calls = [threading.Thread(target=lambda: results.append(_play())) for _ in range(2)]
    for call in calls:
        call.start()
    for call in calls:
        call.join(30)

    assert [r["status"] for r in results] == [200, 200]
    assert sorted(network.api_tokens) == ["at-1", "at-1", "at-2", "at-2"]
    assert sum(p["grant_type"] == "refresh_token" for p in network.token_posts) == 1

    network.together = None
    network.rejected.update({"at-2", "at-3"})  # a renewed token the API also refuses is answered, not renewed again
    assert _play()["status"] == 401 and network.api_tokens[-2:] == ["at-2", "at-3"]
    assert sum(p["grant_type"] == "refresh_token" for p in network.token_posts) == 2

    network.refresh_tokens.clear()  # the user removed the app at the identity provider
    posts, sent = len(network.token_posts), len(network.api_tokens)
    assert _play() == {"error": "sign_in_required", "state": "revoked", "pid": pid}
    assert _play() == {"error": "sign_in_required", "state": "revoked", "pid": pid}
    assert (len(network.token_posts), len(network.api_tokens)) == (posts + 1, sent + 1)
    quarantined = _auth_json()["plugin_oauth"]["tunes:tunes"]
    assert quarantined["dead"] == "invalid_grant" and set(quarantined) == {"dead", "fingerprint"}


def test_provider_store_keeps_the_legacy_login_for_upgrade_and_rollback(tunes):
    network, cli, pid = tunes("provider")
    network.refresh_tokens.add("rt-legacy")
    legacy = {"client_id": CLIENT_ID, "access_token": "at-legacy", "refresh_token": "rt-legacy",
              "expires_at": "2020-01-01T00:00:00+00:00", "auth_type": "oauth_pkce",
              "api_base_url": "https://api.example.com/v1"}
    store = _home() / "auth.json"
    store.write_text(json.dumps({"version": 1, "providers": {"tunes": legacy}}))
    assert _play()["state"] == "sign_in_needed" and not network.api_tokens
    legacy["accounts_base_url"] = "https://idp.example.com"
    store.write_text(json.dumps({"version": 1, "providers": {"tunes": legacy}}))

    assert _play()["status"] == 200 and network.api_tokens == ["at-1"]
    state = _auth_json()["providers"]["tunes"]
    assert (state["refresh_token"], state["api_base_url"], state["client_id"]) == (
        "rt-1", "https://api.example.com/v1", CLIENT_ID)
    assert not _is_expiring(state["expires_at"], 120) and "plugin_oauth" not in _auth_json()

    network.refresh_tokens.clear()
    network.rejected.add("at-1")
    assert _play() == {"error": "sign_in_required", "state": "revoked", "pid": pid}
    quarantined = _auth_json()["providers"]["tunes"]
    assert "refresh_token" not in quarantined and quarantined["last_auth_error"]["code"] == "invalid_grant"

    cli("logout")
    assert "tunes" not in _auth_json()["providers"]
    manifest_file = _home() / "plugins" / "tunes" / "plugin.yaml"
    manifest_file.write_text(manifest_file.read_text().replace("id: tunes", "id: qwen-oauth"))
    with pytest.raises(SystemExit, match="own name"):
        handle_auth_action("status", argparse.Namespace(), "tunes:qwen-oauth")
    entry = {"id": "qwen-oauth", "authorize_url": "https://idp.example.com/a", "token_url": TOKEN_URL,
             "scopes": ["x"], "client_id_env": "TUNES_CLIENT_ID", "hosts": ["api.example.com"], "store": "provider"}
    manifest = {"name": "qwen-oauth", "optional_env": ["TUNES_CLIENT_ID"], "oauth": [entry]}
    assert any("Hermes provider" in p for p in oauth_admission_problems(manifest, _home() / "plugins" / "qwen-oauth"))


def test_provider_store_cleanup_ownership_nested_keys_surface_and_unscoped_error(tunes, tmp_path, monkeypatch, capsys):
    from agent.secret_scope import UnscopedSecretError
    from hermes_cli import plugin_oauth, plugin_provider_requests as ppr
    from hermes_cli.plugins_cmd_catalog import plugin_surface, surface_delta
    from hermes_sdk import OAuthError

    _, cli, _ = tunes("provider")
    cli("login")
    assert "tunes" in _auth_json()["providers"]

    # Unrelated provider (no fingerprint) and credential_pool entry are untouched by sign_out / forget_plugin_grants.
    store_path = _home() / "auth.json"
    data = json.loads(store_path.read_text(encoding="utf-8"))
    data["credential_pool"] = {"tunes": [{"access_token": "pool-keep"}], "other": [{"access_token": "p2"}]}
    data["providers"]["other"] = {"access_token": "third-party-keep"}
    store_path.write_text(json.dumps(data), encoding="utf-8")

    # forget_plugin_grants cleans up owned store: provider grant, preserving credential_pool and unrelated providers.
    plugin_oauth.forget_plugin_grants("tunes")
    plugin_oauth.forget_plugin_grants("other")
    after = _auth_json()
    assert "tunes" not in after["providers"]
    assert after["providers"]["other"] == {"access_token": "third-party-keep"}
    assert after["credential_pool"]["tunes"] == [{"access_token": "pool-keep"}]

    # sign_out refuses to delete an un-owned provider entry and preserves credential_pool.
    data = _auth_json()
    data["providers"]["tunes"] = {"access_token": "foreign-token"}
    store_path.write_text(json.dumps(data), encoding="utf-8")
    ctx_oauth = plugins.get_plugin_manager()._plugins["tunes"].manifest.path
    assert ctx_oauth is not None
    facade = plugin_oauth.PluginOAuth(Path(ctx_oauth), lambda: _home())
    assert facade.sign_out("tunes") is False
    capsys.readouterr()
    assert handle_auth_action("logout", argparse.Namespace(), "tunes:tunes") is True
    logout_out = capsys.readouterr().out
    assert "not written by this plugin" in logout_out and "was removed" not in logout_out
    assert _auth_json()["providers"]["tunes"] == {"access_token": "foreign-token"}
    assert _auth_json()["credential_pool"]["tunes"] == [{"access_token": "pool-keep"}]

    # Post-removal `hermes auth logout tunes:tunes` drops an owned store: provider grant.
    cli("login")
    import shutil
    shutil.rmtree(Path(ctx_oauth))
    assert handle_auth_action("logout", argparse.Namespace(), "tunes:tunes") is True
    assert "tunes" not in _auth_json()["providers"]
    assert _auth_json()["credential_pool"]["tunes"] == [{"access_token": "pool-keep"}]
    assert handle_auth_action("logout", argparse.Namespace(), "other:other") is None
    assert _auth_json()["providers"]["other"] == {"access_token": "third-party-keep"}

    # Nested plugin key (team/demo) with store: provider is rejected consistently by admission and _slot_for.
    nested = _home() / "plugins" / "team" / "demo"
    nested.mkdir(parents=True)
    nested_entry = {
        "id": "demo", "authorize_url": "https://idp.example.com/a", "token_url": TOKEN_URL,
        "scopes": ["x"], "client_id_env": "TUNES_CLIENT_ID", "hosts": ["api.example.com"], "store": "provider",
    }
    nested_manifest = {"name": "demo", "optional_env": ["TUNES_CLIENT_ID"], "oauth": [nested_entry]}
    assert any("team/demo" in p for p in oauth_admission_problems(nested_manifest, nested))
    (nested / "plugin.yaml").write_text(json.dumps(nested_manifest), encoding="utf-8")
    with pytest.raises(PermissionError, match="team/demo"):
        plugin_oauth._slot_for(nested, plugin_oauth.parse_oauth_clients(nested_manifest)[0][0])

    # oauth_surface includes store so flipping plugin -> provider triggers a consent delta.
    base_entry = {**nested_entry, "id": "tunes", "store": "plugin"}
    prov_entry = {**base_entry, "store": "provider"}
    s_plugin = plugin_oauth.oauth_surface({"oauth": [base_entry]})
    s_provider = plugin_oauth.oauth_surface({"oauth": [prov_entry]})
    assert s_plugin != s_provider and any("store=provider" in line for line in s_provider)
    assert "oauth" in surface_delta(
        plugin_surface({"name": "tunes", "oauth": [base_entry]}, tmp_path),
        plugin_surface({"name": "tunes", "oauth": [prov_entry]}, tmp_path),
    )

    # PluginOAuth._run wraps UnscopedSecretError cleanly as OAuthError(reason="refused").
    demo_facade = plugin_oauth.PluginOAuth(nested, lambda: _home())

    def raise_unscoped(_slot):
        raise UnscopedSecretError("TUNES_CLIENT_ID", "no scope active")

    with pytest.raises(OAuthError) as excinfo:
        demo_facade._run("demo", raise_unscoped)
    assert excinfo.value.reason == "refused"
    flat = _home() / "plugins" / "flat"
    flat.mkdir(parents=True)
    flat_entry = {**base_entry, "id": "flat"}
    (flat / "plugin.yaml").write_text(json.dumps({"name": "flat", "oauth": [flat_entry]}), encoding="utf-8")
    flat_facade = plugin_oauth.PluginOAuth(flat, lambda: _home())
    with pytest.raises(OAuthError) as excinfo2:
        flat_facade._run("flat", raise_unscoped)
    assert excinfo2.value.reason == "refused" and "TUNES_CLIENT_ID" in str(excinfo2.value)

    # _send_signed terminates after 2 attempts on empty bearer and missing Authorization header (no loop / KeyError).
    for header_map in ({"Authorization": "Bearer "}, {}):
        sent_count = 0
        renew_calls: list[str] = []

        def answer(_self, _req):
            nonlocal sent_count
            sent_count += 1
            return httpx.Response(401, content=b"nope")

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", answer)
        signer = ppr._Signer(
            origins=frozenset({("https", "api.example.com", 443)}),
            resolve=lambda url, h=header_map: (dict(h), url),
            renew=lambda url, rej, h=header_map, rc=renew_calls: (rc.append(rej) or dict(h), url),
        )
        resp = ppr._send_signed("test", signer, "GET", "https://api.example.com/v1")
        assert resp.status == 401 and sent_count == 2 and renew_calls == [""]
