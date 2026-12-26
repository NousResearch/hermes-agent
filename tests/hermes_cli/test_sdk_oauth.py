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
from hermes_cli.plugin_oauth import forget_plugin_grants, handle_auth_action, oauth_admission_problems
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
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
        self.refuses_early = False  # as hh.ru: no refresh before the access token expires
        self.issued = 0
        self.logins: list[pkce.OAuthPKCEConfig] = []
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
            if self.refuses_early:
                return httpx.Response(400, json={"error": "invalid_grant", "error_description": "token not expired"})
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
        network.logins.append(cfg)
        print(f"Open this URL to authorize Hermes with {provider}: {cfg.authorize_url}")
        exchange = {"grant_type": "authorization_code", "code": "consented",
                    "redirect_uri": "http://127.0.0.1/callback", "code_verifier": "verifier"}
        return pkce._post_token(provider, cfg, exchange, code="oauth_token_exchange_failed")

    monkeypatch.setattr(pkce, "login", consent)

    def start(store: str = "plugin", companion: str = ""):
        (folder / "plugin.yaml").write_text(
            "name: tunes\nversion: 1.0.0\ndescription: Play music\nprovides_tools: [tunes_play]\n"
            "optional_env:\n  - name: TUNES_CLIENT_ID\n"
            "oauth:\n  - id: tunes\n    authorize_url: https://idp.example.com/authorize\n"
            f"    token_url: {TOKEN_URL}\n    scopes: [play, read]\n    client_id_env: TUNES_CLIENT_ID\n"
            f"    hosts: [api.example.com]\n    store: {store}\n"
            + (f"provides_model_providers: [{companion}]\n" if companion else ""))
        (folder / "__init__.py").write_text(_SOURCE)
        if companion:
            _write_provider(folder / companion, "tunes")
        report = validate_plugin_dir(folder)
        assert report.ok and not report.warnings, [c for c in report.checks if not c[1]] + report.warnings
        plugins.discover_plugins(force=True)
        manager = plugins.get_plugin_manager()
        assert not manager.failed_loads()
        parser = argparse.ArgumentParser()
        _attach_plugin_cli_command(parser.add_subparsers(dest="command"), manager._cli_commands["tunes"])

        def cli(*argv: str) -> None:
            parsed = parser.parse_args(["tunes", *argv])
            parsed.func(parsed)

        pid = os.getpid() if request.param == "in_process" else manager._plugin_host().info["pid"]
        return network, cli, pid

    yield start
    plugins.get_plugin_manager().unload()


_SOURCE = """
import os
from hermes_sdk import CliArgument, OAuthError, Plugin, ToolCall

plugin = Plugin()

@plugin.cli_command('tunes', arguments=(CliArgument('action', choices=('login', 'status', 'logout', 'details')),
                                         CliArgument('--redirect'), CliArgument('--scope', repeat=True)))
def tunes(ctx, args):
    oauth = ctx.services.oauth
    if args['action'] == 'login':
        try:
            return oauth.sign_in('tunes', open_browser=False, redirect_uri=args['redirect'], scopes=args['scope']).state
        except OAuthError as error:
            return f'{error.reason}: {error}'
    if args['action'] == 'details':
        status = oauth.status('tunes')
        return repr((status.scopes, status.refreshable, status.revoked_reason))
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


def test_a_401_at_an_idp_that_refuses_early_refresh_keeps_the_sign_in(tunes):
    """The API refuses a token the IdP still calls valid. The plugin gets the API's 401, not a lost sign-in."""
    network, cli, pid = tunes()
    cli("login")
    grant = _auth_json()["plugin_oauth"]["tunes:tunes"]
    network.rejected.add("at-1")
    network.refuses_early = True

    played = _play()
    assert (played.get("status"), played["state"], played["pid"]) == (401, "signed_in", pid)
    assert network.api_tokens == ["at-1", "at-1"]  # one retry, then the API's answer
    assert _auth_json()["plugin_oauth"]["tunes:tunes"] == grant

    network.rejected.clear()  # the refusal was the API's own hiccup
    assert _play()["status"] == 200


def test_one_sign_in_can_use_the_users_redirect_and_fewer_scopes(tunes, capsys):
    network, cli, _ = tunes()

    def details() -> str:
        capsys.readouterr()
        cli("details")
        return capsys.readouterr().out.strip()

    assert details() == "((), False, None)"
    cli("login", "--redirect", "https://localhost:8899/user/callback", "--scope", "play")
    sent = network.logins[-1]
    assert (sent.redirect_tls, sent.redirect_host, sent.redirect_port, sent.redirect_path, sent.scopes) == (
        True, "localhost", 8899, "/user/callback", ("play",))
    assert details() == "(('play',), True, None)"
    network.rejected.add("at-1")
    assert _play()["status"] == 200  # the grant still belongs to the declared entry, and a refresh keeps its scopes
    assert details() == "(('play',), True, None)"

    cli("login")  # the next one is as declared again
    assert (network.logins[-1].redirect_tls, network.logins[-1].redirect_port) == (False, 0)
    assert details() == "(('play', 'read'), True, None)"
    store = _auth_json()
    del store["plugin_oauth"]["tunes:tunes"]["granted_scopes"]  # as an earlier Hermes saved it
    (_home() / "auth.json").write_text(json.dumps(store))
    assert details() == "(('play', 'read'), True, None)"

    network.rejected.update({"at-2", "at-3"})
    network.refresh_tokens.clear()
    assert _play()["state"] == "revoked" and details() == "((), False, 'invalid_grant')"


@pytest.mark.parametrize("argv", [
    ("--scope", "admin"), ("--scope", "play", "--scope", "admin"),
    ("--redirect", "https://evil.example.com:8899/cb"), ("--redirect", "http://0.0.0.0:8899/cb"),
    ("--redirect", "http://127.0.0.1:80/cb"), ("--redirect", "http://127.0.0.1/cb"),
    ("--redirect", "http://u:p@127.0.0.1:8899/cb"), ("--redirect", "http://127.0.0.1:8899/cb?x=1"),
    ("--redirect", "http://127.0.0.1:8899/a/../cb"), ("--redirect", "http://LOCALHOST:8899/cb"),
])
def test_a_sign_in_cannot_widen_the_declared_consent(tunes, capsys, argv):
    network, cli, _ = tunes()
    cli("login", *argv)
    assert capsys.readouterr().out.startswith("refused: ")
    assert network.logins == [] and network.token_posts == []


def _write_provider(folder: Path, name: str) -> None:
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text(
        f"name: {folder.name}\nversion: 1.0.0\ndescription: Models\nkind: model-provider\n")
    (folder / "__init__.py").write_text(
        "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
        f"register_provider(ProviderProfile(name={name!r}, base_url='https://api.example.com/v1',"
        f" env_vars=('{name.upper()}_API_KEY',)))\n")


def test_provider_store_is_open_to_the_plugins_own_model_provider_only(tunes):
    import providers
    from hermes_cli.auth import PROVIDER_REGISTRY

    with isolated_provider_registry():
        _, cli, _ = tunes("provider", "models")
        providers.refresh_bound_home()
        assert "tunes" in PROVIDER_REGISTRY, providers.plugin_load_errors()
        cli("login")
        assert _play()["status"] == 200 and _auth_json()["providers"]["tunes"]["access_token"] == "at-1"
        cli("logout")
        assert "tunes" not in _auth_json()["providers"]
        cli("login")
        forget_plugin_grants("tunes")  # `hermes plugins remove`
        assert "tunes" not in _auth_json()["providers"]

        _write_provider(_home() / "plugins" / "rival", "rival")
        config = _home() / "config.yaml"
        config.write_text(config.read_text().replace("[tunes]", "[tunes, rival]"))
        providers.refresh_bound_home()
        assert "rival" in PROVIDER_REGISTRY, providers.plugin_load_errors()
        # Refused: a provider of another package, and built-in ones, even from a folder of that name.
        for name, folder in (("rival", _home() / "elsewhere" / "rival"), ("openrouter", _home() / "plugins" / "openrouter"),
                             ("deepseek", _home() / "plugins" / "deepseek")):
            entry = {"id": name, "authorize_url": "https://idp.example.com/a", "token_url": TOKEN_URL, "scopes": ["x"],
                     "client_id_env": "TUNES_CLIENT_ID", "hosts": ["api.example.com"], "store": "provider"}
            manifest = {"name": name, "optional_env": ["TUNES_CLIENT_ID"], "oauth": [entry]}
            assert any("Hermes provider" in p for p in oauth_admission_problems(manifest, folder)), name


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
