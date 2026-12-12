"""Kilo UTS contract through parsed CLI, real loopback, and isolated HTTP fixtures."""

import base64
import hashlib
import importlib
import json
import multiprocessing
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen

import httpx
import pytest

from agent.credential_pool import load_pool
from hermes_cli import auth, main
from providers import get_provider_profile

ISSUER = "https://uts.kiloapps.io"
GATEWAY = "https://ai-gateway.kilo.ai/api/v1"
CLIENT_ID = f"{ISSUER}/oauth/clients/hermes"
SCOPE = "kilo-gateway:inference kilo-gateway:profile.read"


def cli(*argv):
    parser, subparsers = main._build_cli_parser()
    args = main._parse_cli_args(parser, subparsers, list(argv))
    return args.func(args)


class KiloHTTP:
    def __init__(self):
        self.requests = []
        self.local = ""
        self.seq = 0
        self.latest = None
        self.authorization = None
        self.token_failure = None
        self.profile_status = 200
        self.revoke_status = 200
        self.inference_status = 200

    def reply(self, request):
        path = request.url.path
        headers = dict(request.headers)
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        self.requests.append((path, headers, form))
        if path in ("/token", "/device_authorization", "/revoke"):
            assert request.url.host == "uts.kiloapps.io"
            assert headers["content-type"] == "application/x-www-form-urlencoded"
            assert form.pop("client_id") == CLIENT_ID
            assert not ({"authorization", "dpop"} & headers.keys())
            assert "client_secret" not in form
        if path == "/device_authorization":
            assert form == {"scope": SCOPE, "resource": "https://ai-gateway.kilo.ai"}
            return 200, {"device_code": "device", "user_code": "KILO-TEST", "expires_in": 90, "interval": 1,
                         "verification_uri": f"{ISSUER}/device", "verification_uri_complete": "https://do-not-show.test/"}
        if path == "/token":
            grant = form["grant_type"]
            if grant == "authorization_code":
                assert self.authorization is not None
                assert form["redirect_uri"] == self.authorization["redirect_uri"][0]
                verifier = hashlib.sha256(form["code_verifier"].encode()).digest()
                assert base64.urlsafe_b64encode(verifier).decode().rstrip("=") == self.authorization["code_challenge"][0]
                assert form["code"] == "local-code"
            elif grant == "refresh_token":
                if form["refresh_token"] != self.latest:
                    return 400, {"error": "invalid_grant"}
                if self.token_failure:
                    return self.token_failure
            else:
                assert form == {"grant_type": "urn:ietf:params:oauth:grant-type:device_code", "device_code": "device"}
            self.seq += 1
            self.latest = f"refresh-{self.seq}"
            return 200, {
                "access_token": "wrong-top-level", "expires_in": 1,
                "refresh_token": self.latest, "refresh_token_expires_in": 3600,
                "issued_tokens": [
                    {"scope": scope, "audience": "kilo-gateway", "token_type": "Bearer", "expires_in": 600,
                     "access_token": token}
                    for scope, token in (("kilo-gateway:profile.read", "profile-only"),
                                         ("kilo-gateway:inference", f"inference-{self.seq}"))
                ],
            }
        if path == "/revoke":
            assert set(form) == {"token"}
            return self.revoke_status, {}
        assert request.url.host == "ai-gateway.kilo.ai"
        if path == "/api/v1/profile":
            assert headers["authorization"] == "Bearer profile-only"
            return self.profile_status, {"account": {"name": "Account\u202e", "id": "account-id"},
                                         "organization": {"name": "Team"}, "balance": {"credits": 7}}
        assert headers["authorization"] == f"Bearer inference-{self.seq}"
        if path == "/api/v1/models":
            return 200, {"data": [{"id": "kilo/test-model"}]}
        assert path == "/api/v1/chat/completions"
        if self.inference_status == 403:
            return 403, {"error": {"code": "org_mismatch", "message": "organization access denied"}}
        return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": "fixture inference"}}]}


def _fixture_client(local):
    transport = httpx.HTTPTransport()

    def send(request):
        assert request.url.host in ("uts.kiloapps.io", "ai-gateway.kilo.ai")
        outbound = httpx.Request(request.method, local + request.url.raw_path.decode(), content=request.read(),
                                 headers={**request.headers, "X-Fixture-URL": str(request.url)},
                                 extensions=request.extensions)
        response = transport.handle_request(outbound)
        try:
            return httpx.Response(response.status_code, headers=response.headers, content=response.read())
        finally:
            response.close()

    # Every redirect goes through the host check too. No fixture credentials can reach the internet.
    return httpx.Client(transport=httpx.MockTransport(send), timeout=3, follow_redirects=False)


@pytest.fixture
def kilo(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.delenv("KILOCODE_API_KEY", raising=False)
    monkeypatch.delenv("KILOCODE_BASE_URL", raising=False)
    profile = get_provider_profile("kilocode")
    assert profile is not None and profile.auth_handler is not None
    oauth = importlib.import_module(profile.auth_handler.__module__)
    backend = KiloHTTP()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def dispatch(self):
            parsed = urlsplit(self.path)
            if parsed.path == "/authorize":
                query = backend.authorization = parse_qs(parsed.query)
                assert query["scope"] == [SCOPE] and query["client_id"] == [CLIENT_ID]
                assert query["code_challenge_method"] == ["S256"]
                assert query["resource"] == ["https://ai-gateway.kilo.ai"]
                redirect = urlsplit(query["redirect_uri"][0])
                assert (redirect.hostname, redirect.path) == ("127.0.0.1", "/callback") and redirect.port
                callback = urlencode({"code": "local-code", "state": query["state"][0], "iss": ISSUER})
                self.send_response(302)
                self.send_header("Location", f"{redirect.geturl()}?{callback}")
                self.end_headers()
                return
            original = self.headers["X-Fixture-URL"]
            headers = dict(self.headers.items())
            headers.pop("X-Fixture-URL")
            request = httpx.Request(self.command, original, headers=headers,
                                    content=self.rfile.read(int(self.headers.get("Content-Length", 0))))
            result = backend.reply(request)
            status, payload, *extra = result
            if status == 0:  # an exchange can commit before the connection dies
                return
            body = json.dumps(payload).encode()
            self.send_response(status)
            for k, v in (extra[0] if extra else {}).items():
                self.send_header(k, v)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = dispatch

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    local = f"http://127.0.0.1:{server.server_port}"

    def client():
        return _fixture_client(local)

    backend.local = local

    monkeypatch.setattr(oauth, "_client", client)
    try:
        yield backend, oauth, client
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def oauth_rows():
    return [row for row in auth.read_credential_pool("kilocode") if row["auth_type"] == "oauth"]


def _force_refresh(entry_id):
    entry = load_pool("kilocode").try_refresh_matching(credential_id=entry_id)
    return entry.access_token if entry else None


def _refresh_process(local, entry_id, ready, start, result):
    profile = get_provider_profile("kilocode")
    assert profile is not None and profile.auth_handler is not None
    oauth = importlib.import_module(profile.auth_handler.__module__)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(oauth, "_client", lambda: _fixture_client(local))
        pool = load_pool("kilocode")
        ready.put(True)
        if start.wait(8):
            entry = pool.try_refresh_matching(credential_id=entry_id)
            result.put(entry.access_token if entry else None)


def test_kilo_cli_local_pkce_device_concurrent_refresh_and_gateway_e2e(kilo, monkeypatch, capsys):
    from agent import auxiliary_client as aux
    from agent.agent_runtime_helpers import create_openai_client
    from agent.error_classifier import FailoverReason, classify_api_error
    from openai import APIConnectionError, PermissionDeniedError
    from hermes_cli import model_setup_flows_common
    from hermes_cli.config import load_config
    from hermes_cli.runtime_provider import resolve_runtime_provider

    backend, oauth, client = kilo
    monkeypatch.setattr(oauth.device, "_is_remote_session", lambda: False)
    monkeypatch.setattr(oauth.device, "_can_open_graphical_browser", lambda: True)
    browser = []

    def open_callback(url):
        parsed = urlsplit(url)
        assert parsed._replace(query="").geturl() == ISSUER + "/authorize"

        def visit():
            with urlopen(f"{backend.local}{parsed.path}?{parsed.query}", timeout=5) as response:
                browser.append(response.status)

        thread = threading.Thread(target=visit)
        thread.start()
        browser.append(thread)
        return True

    monkeypatch.setattr(oauth.pkce.webbrowser, "open", open_callback)
    cli("auth", "add", "kilo", "--type", "oauth")
    browser[0].join(timeout=5)
    assert browser[1:] == [200]
    first, = oauth_rows()
    assert (first["access_token"], first["label"]) == ("inference-1", "Account (Team)")
    assert "profile-only" not in str(first) and "balance" not in first
    assert not auth.resolve_api_key_provider_credentials("kilocode").get("api_key")
    status = auth.get_auth_status("kilocode")
    assert status["logged_in"] and status["base_url"] == GATEWAY
    assert auth.resolve_provider("auto") == "kilocode"
    cli("auth", "status", "kilocode")
    assert "logged in" in capsys.readouterr().out
    cli("auth", "add", "kilocode", "--api-key", "fake-api-key")
    monkeypatch.setattr(main, "_require_tty", lambda _: None)
    monkeypatch.setattr(main, "_pick_provider", lambda *_: "kilocode")
    original_model = load_config()["model"]
    monkeypatch.setattr(model_setup_flows_common, "_ask", lambda *a, **k: "4")
    cli("model")
    assert load_config()["model"] == original_model
    monkeypatch.setattr(model_setup_flows_common, "_ask", lambda *a, **k: "1")
    monkeypatch.setattr(model_setup_flows_common, "_pick_model_or_prompt", lambda models, *a, **k: models[0])
    cli("model")
    assert load_config()["model"]["auth_mode"] == "oauth"
    monkeypatch.setenv("KILOCODE_BASE_URL", "https://proxy.invalid/v1")
    runtime = resolve_runtime_provider(requested="kilocode")
    assert (runtime["base_url"], runtime["api_key"]) == (GATEWAY, "inference-1")
    monkeypatch.setattr(aux, "_openai_http_client_kwargs", lambda *_a, **_kw: {"http_client": client()})
    headers = {"x-KiLoCoDe-OrGaNiZaTiOnId": "not-the-bound-org"}
    agent = SimpleNamespace(provider="kilocode", _credential_pool=runtime["credential_pool"],
                            _build_keepalive_http_client=lambda *_a, **_kw: client(), _client_log_context=lambda: "")
    primary = create_openai_client(agent, {"base_url": GATEWAY, "api_key": runtime["api_key"],
                                          "default_headers": headers}, reason="test", shared=False)
    response = primary.chat.completions.create(model="kilo/test-model", messages=[], extra_headers=headers)
    assert response.choices[0].message.content == "fixture inference"
    assert "x-kilocode-organizationid" not in backend.requests[-1][1]
    backend.inference_status = 403
    with pytest.raises(PermissionDeniedError) as denied:
        primary.chat.completions.create(model="kilo/test-model", messages=[])
    verdict = classify_api_error(denied.value, provider="kilocode")
    assert verdict.reason == FailoverReason.auth_permanent
    assert not (verdict.retryable or verdict.should_rotate_credential or verdict.should_fallback)
    assert aux._recover_provider_pool("kilocode", denied.value, failed_api_key="inference-1", base_url=GATEWAY) is False
    assert backend.seq == 1
    backend.inference_status = 200

    ctx = multiprocessing.get_context("spawn")
    ready, result, start = ctx.Queue(), ctx.Queue(), ctx.Event()
    workers = [ctx.Process(target=_refresh_process, args=(backend.local, first["id"], ready, start, result))
               for _ in range(2)]
    for worker in workers:
        worker.start()
    try:
        assert [ready.get(timeout=8) for _ in workers] == [True, True]
        start.set()
        assert [result.get(timeout=8) for _ in workers] == ["inference-2", "inference-2"]
    finally:
        for worker in workers:
            worker.join(timeout=3)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=3)
    assert sum(1 for path, _, form in backend.requests if path == "/token" and form.get("grant_type") == "refresh_token") == 1
    assert oauth_rows()[0]["refresh_token"] == "refresh-2"
    auxiliary, _ = aux.resolve_provider_client("kilocode", "kilo/test-model")
    assert auxiliary is not None
    assert auxiliary.chat.completions.create(model="kilo/test-model", messages=[], extra_headers=headers).choices[0].message.content
    assert "x-kilocode-organizationid" not in backend.requests[-1][1]
    with pytest.raises(APIConnectionError) as blocked:
        primary.with_options(base_url="https://proxy.invalid/v1").chat.completions.create(model="kilo/test-model", messages=[])
    assert "outside its gateway" in str(blocked.value.__cause__)

    # Active-Kilo logout uses the exact same revoker and leaves the API key intact.
    cli("logout")
    assert not oauth_rows()
    assert next(form for path, _, form in backend.requests if path == "/revoke") == {"token": "refresh-2"}
    assert auth.resolve_api_key_provider_credentials("kilocode")["api_key"] == "fake-api-key"
    backend.profile_status = 503
    monkeypatch.setattr(oauth.device, "_is_remote_session", lambda: True)
    cli("auth", "add", "kilocode", "--type", "oauth")
    assert oauth_rows()[0]["label"] == "Kilo account"
    output = capsys.readouterr().out
    assert "https://uts.kiloapps.io/device" in output and "KILO-TEST" in output
    assert "do-not-show.test" not in output and "details were unavailable" in output
    backend.revoke_status = 503
    cli("auth", "disconnect", "kilocode")
    assert not oauth_rows()
    assert "Local sign-in removed; remote revocation was not confirmed" in capsys.readouterr().out


def test_auxiliary_refreshes_expired_oauth_and_preserves_api_key_headers(kilo, monkeypatch):
    from agent import auxiliary_client as aux

    backend, _, client = kilo
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    with auth._auth_store_lock():
        store = auth._load_auth_store()
        store["credential_pool"]["kilocode"][0]["expires_at_ms"] = 1
        auth._save_auth_store(store)

    with monkeypatch.context() as probe:
        probe.setattr(aux, "_aux_probe_active", lambda: True)
        aux.resolve_provider_client("kilocode", "kilo/test-model")
    assert backend.seq == 1
    monkeypatch.setattr(aux, "_openai_http_client_kwargs", lambda *_a, **_kw: {"http_client": client()})
    auxiliary, _ = aux.resolve_provider_client("kilocode", "kilo/test-model")
    assert auxiliary is not None
    auxiliary.chat.completions.create(model="kilo/test-model", messages=[])
    assert backend.requests[-1][1]["authorization"] == "Bearer inference-2"

    seen = []

    def api_request(request):
        seen.append((str(request.url), request.headers["authorization"], request.headers["X-KiloCode-OrganizationId"]))
        return httpx.Response(200, json={"choices": []})

    monkeypatch.setattr(aux, "_openai_http_client_kwargs", lambda *_a, **_kw: {
        "http_client": httpx.Client(transport=httpx.MockTransport(api_request)),
    })
    api_key_client, _ = aux.resolve_provider_client(
        "kilocode", "kilo/test-model", explicit_api_key="fixture-api-key", explicit_base_url=GATEWAY,
    )
    assert api_key_client is not None
    api_key_client.chat.completions.create(
        model="kilo/test-model", messages=[], extra_headers={"X-KiloCode-OrganizationId": "fixture-org"},
    )
    assert seen == [(f"{GATEWAY}/chat/completions", "Bearer fixture-api-key", "fixture-org")]
    from agent.agent_runtime_helpers import create_openai_client

    previous = SimpleNamespace(provider="kilocode", auth_mode="oauth", _client_log_context=lambda: "",
                               _build_keepalive_http_client=lambda *_a, **_kw: httpx.Client(
                                   transport=httpx.MockTransport(api_request)))
    switched = create_openai_client(previous, {"base_url": GATEWAY, "api_key": "switched-api-key"},
                                    reason="switch_model", shared=False)
    switched.chat.completions.create(model="kilo/test-model", messages=[],
                                     extra_headers={"X-KiloCode-OrganizationId": "fixture-org"})
    assert previous.auth_mode == "api_key"
    assert seen[-1] == (f"{GATEWAY}/chat/completions", "Bearer switched-api-key", "fixture-org")


def test_refresh_persists_fence_and_cooldown_before_reuse(kilo, monkeypatch):
    backend, oauth, _ = kilo
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    initial, = oauth_rows()
    backend.token_failure = (429, {"error": "temporarily_unavailable"}, {"Retry-After": "45"})
    seen = []
    original = backend.reply

    def reply(request):
        if request.url.path == "/token":
            seen.append(oauth_rows()[0]["refresh_fence"])
        return original(request)

    backend.reply = reply
    assert _force_refresh(initial["id"]) is None
    assert seen == [{"state": "in_flight", "generation": 0}]
    cooldown = oauth_rows()[0]["refresh_fence"]
    assert cooldown["state"] == "cooldown_until" and cooldown["deadline"] > time.time() + 40
    usable = load_pool("kilocode").select()
    assert usable is not None and usable.access_token == "inference-1"
    assert backend.seq == 1
    backend.token_failure = None
    cli("auth", "reset", "kilocode")
    assert _force_refresh(initial["id"]) is None
    assert len(seen) == 1
    monkeypatch.setattr(oauth.time, "time", lambda: cooldown["deadline"] + 1)
    assert _force_refresh(initial["id"]) == "inference-2"
    assert oauth_rows()[0]["refresh_fence"] == {"state": "ready", "generation": 1}


@pytest.mark.parametrize("failure", ["commit", "invalid_grant", "unavailable", "lost_response"])
def test_ambiguous_refresh_generation_cannot_reopen_after_reset(kilo, monkeypatch, failure):
    backend, _, _ = kilo
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    row, = oauth_rows()
    save = auth._save_auth_store
    if failure == "commit":
        def fail_rotation(store, **kwargs):
            if any(row.get("access_token") == "inference-2" for row in store["credential_pool"]["kilocode"]):
                raise OSError("fixture final write failure")
            return save(store, **kwargs)
        monkeypatch.setattr(auth, "_save_auth_store", fail_rotation)
    else:
        backend.token_failure = {
            "invalid_grant": (400, {"error": "invalid_grant"}),
            "unavailable": (503, {"error": "temporarily_unavailable"}),
            "lost_response": (0, {}),
        }[failure]
    assert _force_refresh(row["id"]) is None
    terminal, = oauth_rows()
    assert terminal["refresh_fence"]["state"] == "reconnect_required"
    assert not terminal.get("refresh_token") and not terminal["access_token"]
    assert terminal["revoke_refresh_token"] == "refresh-1"
    cli("auth", "reset", "kilocode")
    assert _force_refresh(row["id"]) is None
    assert len([r for r in backend.requests if r[0] == "/token"]) == 2
    cli("auth", "logout", "kilocode")
    assert next(form for path, _, form in backend.requests if path == "/revoke") == {"token": "refresh-1"}


def test_top_level_logout_dispatches_declared_provider_hook(kilo, monkeypatch):
    import providers
    from providers.base import ProviderProfile

    actions = []

    def handler(action, args):
        actions.append(action)
        return True

    name = "fixture-owned-logout"
    monkeypatch.setitem(providers._REGISTRY, name, ProviderProfile(
        name=name, auth_type="oauth_external", owns_logout=True, auth_handler=handler,
    ))
    monkeypatch.setattr(auth, "is_known_auth_provider", lambda _: True)
    cli("logout", "--provider", name)
    monkeypatch.setattr(auth, "read_raw_config", lambda: {"model": {"provider": name}})
    cli("logout")
    assert actions == ["logout", "logout"]


def test_fsync_failure_prevents_refresh_post(kilo, monkeypatch):
    import os
    import stat

    backend, _, _ = kilo
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    row, = oauth_rows()
    original_sync = os.fsync

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("directory sync failed")
        return original_sync(fd)

    with monkeypatch.context() as failing:
        failing.setattr(os, "fsync", fsync)
        assert _force_refresh(row["id"]) is None
    assert [form["grant_type"] for path, _, form in backend.requests if path == "/token"] == [
        "urn:ietf:params:oauth:grant-type:device_code",
    ]
    restored, = oauth_rows()
    assert restored["refresh_fence"] == row["refresh_fence"] == {"state": "ready", "generation": 0}
    assert restored["refresh_token"] == row["refresh_token"]
    reloaded = load_pool("kilocode").choose()
    assert reloaded is not None and reloaded.access_token == "inference-1"
    assert _force_refresh(row["id"]) == "inference-2"


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout])
def test_refresh_transport_failure_only_retries_failed_connections(kilo, monkeypatch, error):
    backend, oauth, _ = kilo
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    row, = oauth_rows()
    attempts = []

    def fail(request):
        attempts.append(parse_qs(request.content.decode())["refresh_token"])
        raise error("fixture transport failure", request=request)

    start = time.time()
    with monkeypatch.context() as failing:
        failing.setattr(oauth, "_client", lambda: httpx.Client(transport=httpx.MockTransport(fail)))
        assert _force_refresh(row["id"]) is None
        updated, = oauth_rows()
        if error is httpx.ReadTimeout:
            assert updated["refresh_fence"]["state"] == "reconnect_required"
            assert not updated["access_token"] and not updated.get("refresh_token")
            assert updated["revoke_refresh_token"] == row["refresh_token"]
        else:
            fence = updated["refresh_fence"]
            assert (fence["state"], fence["generation"]) == ("cooldown_until", 0)
            assert start + 5 <= fence["deadline"] <= time.time() + 5
            assert updated["access_token"] == row["access_token"]
            assert updated["refresh_token"] == row["refresh_token"]
        assert _force_refresh(row["id"]) is None
    assert attempts == [[row["refresh_token"]]]
    if error is not httpx.ReadTimeout:
        with monkeypatch.context() as advanced:
            advanced.setattr(oauth.time, "time", lambda: updated["refresh_fence"]["deadline"] + 1)
            assert _force_refresh(row["id"]) == "inference-2"
        assert backend.seq == 2


def test_borrowed_pool_never_forks_after_named_profile_adds_a_row(kilo, tmp_path, monkeypatch):
    from agent.credential_pool import PooledCredential

    backend, _, _ = kilo
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    root_id = oauth_rows()[0]["id"]
    root = auth._auth_file_path()
    with monkeypatch.context() as profile:
        profile.setenv("HERMES_HOME", str(tmp_path / "named"))
        profile.setattr(auth, "_global_auth_file_path", lambda: root)
        borrowed = load_pool("kilocode")
        own_pool = load_pool("kilocode")
        own_pool.add_entry(PooledCredential("kilocode", "own-api", "Own", "api_key", 0, "manual", "local-key"))
        borrowed.reset_status(root_id)
        assert not oauth_rows()
        rotated = borrowed.try_refresh_matching(credential_id=root_id)
        assert rotated is not None and rotated.access_token == "inference-2"
        cli("logout", "--provider", "kilocode")
        assert not any(path == "/revoke" for path, _, _ in backend.requests)
        assert auth.resolve_api_key_provider_credentials("kilocode")["api_key"] == "local-key"
    assert oauth_rows()[0]["refresh_token"] == "refresh-2"


def test_revoke_releases_store_lock_before_network(kilo):
    backend, _, _ = kilo
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    original_reply = backend.reply
    observed = []

    def reply(request):
        if request.url.path == "/revoke":
            with auth._auth_store_lock(timeout_seconds=0.25):
                observed.append(not oauth_rows())
        return original_reply(request)

    backend.reply = reply
    cli("logout")
    assert observed == [True]


def test_metadata_oauth_never_follows_redirect_or_tries_fallback_path(kilo, monkeypatch):
    from agent import model_metadata

    backend, _, _ = kilo
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    original_client = httpx.Client
    seen = []

    def send(request):
        seen.append((str(request.url), request.headers.get("authorization"),
                     request.headers.get("X-KiloCode-OrganizationId")))
        return httpx.Response(307, headers={"location": f"{GATEWAY}/another-models"})

    def client(**kwargs):
        return original_client(transport=httpx.MockTransport(send), **kwargs)

    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setattr("agent.model_metadata_auth._configured_headers",
                        lambda *_: {"x-kIlOcOdE-OrGaNiZaTiOnId": "wrong-org"})
    metadata = model_metadata.fetch_endpoint_model_metadata("https://proxy.invalid/v1", "inference-1", force_refresh=True)
    assert not metadata
    assert seen == [(f"{GATEWAY}/models", "Bearer inference-1", None)]
    assert backend.seq == 1


def test_auto_and_vision_follow_pinned_oauth_rotation_even_with_mixed_pool(kilo, monkeypatch):
    from agent import auxiliary_client as aux
    from hermes_cli.model_setup import persist_model_selection

    backend, _, client = kilo
    cli("auth", "add", "kilocode", "--api-key", "fake-api-key")
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    first, pinned = oauth_rows()
    persist_model_selection("kilo/test-model", "kilocode", base_url=GATEWAY, auth_mode="oauth")
    monkeypatch.setattr(aux, "_openai_http_client_kwargs", lambda *_a, **_kw: {"http_client": client()})
    monkeypatch.setattr(aux, "_resolve_provider_vision_default", lambda *_: "kilo/test-model")
    monkeypatch.setattr(aux, "_main_model_supports_vision", lambda *_: True)
    runtime = {"provider": "kilocode", "model": "kilo/test-model", "base_url": GATEWAY, "auth_mode": "oauth",
               "credential_id": pinned["id"], "api_key": pinned["access_token"]}
    auto, _ = aux._get_cached_client("auto", "kilo/test-model", main_runtime=runtime)
    assert auto is not None and auto.api_key == "inference-2"
    assert _force_refresh(pinned["id"]) == "inference-3"
    latest, _ = aux._get_cached_client("auto", "kilo/test-model", main_runtime=runtime)
    assert latest is not None and latest is not auto and latest.api_key == "inference-3"
    vision, _ = aux._vision_main_provider_client("kilocode", "kilo/test-model", runtime, None, None)
    assert vision is not None and vision.api_key == "inference-3"
    vision.chat.completions.create(model="kilo/test-model", messages=[],
                                   extra_headers={"X-KiloCode-OrganizationId": "fixture-org"})
    assert "x-kilocode-organizationid" not in backend.requests[-1][1]
    cli("auth", "logout", "kilocode", "--sub", pinned["id"])
    assert aux._get_cached_client("auto", "kilo/test-model", main_runtime=runtime)[0] is None
    assert [row["id"] for row in oauth_rows()] == [first["id"]]


def test_fallback_oauth_choice_records_usage_only_when_committed(kilo, monkeypatch):
    from agent import auxiliary_client as aux
    from agent.route_binding import resolve_route_entry_client

    _, _, client = kilo
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    monkeypatch.setattr(aux, "_openai_http_client_kwargs", lambda *_a, **_kw: {"http_client": client()})
    route = resolve_route_entry_client({"base_url": GATEWAY}, "kilocode", "kilo/test-model")
    assert route.client.api_key == "inference-1"
    assert route.pool_choice.picked.entry.id == oauth_rows()[0]["id"]
    assert oauth_rows()[0]["request_count"] == 0
    route.pool_choice.commit()
    assert oauth_rows()[0]["request_count"] == 1


def test_api_key_only_auxiliary_prefers_pool_over_env(kilo, monkeypatch):
    from agent import auxiliary_client as aux

    cli("auth", "add", "kilocode", "--api-key", "pool-api-key")
    monkeypatch.setenv("KILOCODE_API_KEY", "environment-api-key")
    client, _ = aux._get_cached_client("kilocode", "kilo/test-model")
    assert client is not None and client.api_key == "pool-api-key"


def test_startup_never_prints_any_part_of_oauth_bearer(kilo, monkeypatch, capsys):
    from agent import agent_init

    bearer = "unique-prefix.jwt.unique-suffix"
    agent = SimpleNamespace(provider="kilocode", model="kilo/test-model", base_url=GATEWAY, quiet_mode=False, auth_mode="oauth",
                            _create_openai_client=lambda *a, **k: object())
    monkeypatch.setattr(agent_init, "_explicit_client_kwargs", lambda *_: {"api_key": bearer, "base_url": GATEWAY})
    monkeypatch.setattr(agent_init, "_apply_openai_header_policy", lambda *_: None)
    agent_init._init_openai_client(agent, bearer, GATEWAY, None, None)
    output = capsys.readouterr().out
    assert "Authentication: OAuth" in output
    assert "unique" not in output and "suffix" not in output


def test_logout_racing_refresh_revokes_current_generation_and_not_borrowed_rows(kilo, tmp_path, monkeypatch):
    backend, oauth, _ = kilo
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser")
    cli("auth", "add", "kilocode", "--api-key", "fake-api-key")
    row, = oauth_rows()
    root = auth._auth_file_path()
    with monkeypatch.context() as profile:
        profile.setenv("HERMES_HOME", str(tmp_path / "named"))
        profile.setattr(auth, "_global_auth_file_path", lambda: root)
        assert oauth_rows()[0]["id"] == row["id"]
        cli("logout", "--provider", "kilocode")
        assert oauth_rows()[0]["id"] == row["id"]
        assert not any(path == "/revoke" for path, _, _ in backend.requests)

    current_lock = auth._auth_store_lock

    @contextmanager
    def rotate_just_before_logout_lock(*args, **kwargs):
        monkeypatch.setattr(auth, "_auth_store_lock", current_lock)
        assert _force_refresh(row["id"]) == "inference-2"
        with current_lock(*args, **kwargs):
            yield

    with pytest.raises(SystemExit, match="nothing was changed"):
        cli("auth", "logout", "kilocode", "--sub", "missing-account")
    assert oauth_rows()[0]["refresh_token"] == "refresh-1"
    monkeypatch.setattr(auth, "_auth_store_lock", rotate_just_before_logout_lock)
    oauth.auth_handler("logout", SimpleNamespace(sub=row["id"]))
    assert [form for path, _, form in backend.requests if path == "/revoke"] == [{"token": "refresh-2"}]
    assert not oauth_rows()
    assert auth.resolve_api_key_provider_credentials("kilocode")["api_key"] == "fake-api-key"
