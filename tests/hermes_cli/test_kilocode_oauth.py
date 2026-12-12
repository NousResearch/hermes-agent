"""Kilo CLI and inference boundaries, exercised without production network access."""

import asyncio
import base64
import hashlib
import importlib
import json
import multiprocessing
import os
import stat
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen

import httpx
import pytest
from openai import APIConnectionError, PermissionDeniedError

from agent.credential_pool import load_pool
from hermes_cli import auth, main
from hermes_cli.runtime_provider import resolve_runtime_provider
from providers import get_provider_profile

ISSUER = "https://uts.kiloapps.io"
CLIENT_ID = f"{ISSUER}/oauth/clients/hermes"
SCOPE = "kilo-gateway:inference"
GATEWAY = "https://ai-gateway.kilo.ai/api/v1"
LEGACY = "https://api.kilo.ai/api/gateway"
MODEL = "kilo/test-model"


def cli(*argv):
    parser, subparsers = main._build_cli_parser()
    args = main._parse_cli_args(parser, subparsers, list(argv))
    return args.func(args)


def rows():
    return [row for row in auth.read_credential_pool("kilocode") if row["auth_type"] == "oauth"]


def change_row(**fields):
    with auth._auth_store_lock():
        data = auth._load_auth_store()
        next(row for row in data["credential_pool"]["kilocode"] if row["auth_type"] == "oauth").update(fields)
        auth._save_auth_store(data)


def grant(generation):
    return {"access_token": "wrong-top-level", "refresh_token": f"refresh-{generation}",
            "refresh_token_expires_in": 3600, "issued_tokens": [
                {"scope": SCOPE, "audience": "kilo-gateway", "token_type": "Bearer", "expires_in": 600,
                 "access_token": f"inference-{generation}"}]}


class FakeUTS:
    def __init__(self):
        self.requests = []
        self.generation = 0
        self.refresh_reply = None
        self.device_replies = deque()
        self.revoke_status = 200
        self.refresh_assertion = None

    def send(self, request):
        assert request.url.host == "uts.kiloapps.io"
        assert request.method == "POST"
        path = request.url.path
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        assert form.pop("client_id") == CLIENT_ID
        assert not ({"authorization", "dpop"} & request.headers.keys())
        self.requests.append((path, form))
        if path == "/device_authorization":
            assert form == {"scope": SCOPE, "resource": "https://ai-gateway.kilo.ai"}
            return httpx.Response(200, json={"device_code": "device", "user_code": "KILO-TEST", "expires_in": 90,
                "interval": 2, "verification_uri": f"{ISSUER}/device", "verification_uri_complete": "https://do-not-show.test/"})
        if path == "/revoke":
            assert set(form) == {"token"}
            return httpx.Response(self.revoke_status, json={})
        assert path == "/token"
        match form["grant_type"]:
            case "refresh_token":
                if self.refresh_assertion:
                    self.refresh_assertion()
                if self.refresh_reply is not None:
                    if isinstance(self.refresh_reply, Exception):
                        raise self.refresh_reply
                    return self.refresh_reply
            case "urn:ietf:params:oauth:grant-type:device_code":
                assert form["device_code"] == "device"
                if self.device_replies:
                    reply = self.device_replies.popleft()
                    if isinstance(reply, Exception):
                        raise reply
                    return reply
            case "authorization_code":
                assert form["code"] == "local-code"
            case _:
                raise AssertionError("Unexpected grant type")
        self.generation += 1
        return httpx.Response(200, json=grant(self.generation))

    def forms(self, path):
        return [form for url, form in self.requests if url == path]


@pytest.fixture
def kilo(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.delenv("KILOCODE_API_KEY", raising=False)
    monkeypatch.delenv("KILOCODE_BASE_URL", raising=False)
    monkeypatch.setattr(auth, "_global_auth_file_path", lambda: None)
    profile = get_provider_profile("kilocode")
    oauth = importlib.import_module(profile.auth_handler.__module__)
    backend = FakeUTS()
    clock = SimpleNamespace(now=0, sleeps=[])

    def wait(seconds):
        clock.sleeps.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(oauth, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=wait, time=time.time))
    monkeypatch.setattr(oauth, "_client", lambda: httpx.Client(transport=httpx.MockTransport(backend.send)))
    return SimpleNamespace(backend=backend, oauth=oauth, profile=profile, clock=clock)


def add(*args):
    cli("auth", "add", "kilocode", "--type", "oauth", "--no-browser", *args)


def test_pkce_login_rejects_bad_issuer_state_and_duplicate_callbacks(kilo, monkeypatch):
    statuses, seen, workers = [], {}, []
    duplicate_seen = threading.Event()
    send = kilo.backend.send

    def exchange(request):
        assert duplicate_seen.wait(3)
        return send(request)

    monkeypatch.setattr(kilo.backend, "send", exchange)

    def authorize(url):
        seen.update(parse_qs(urlsplit(url).query))
        redirect, state = seen["redirect_uri"][0], seen["state"][0]

        def callback(fields):
            try:
                with urlopen(f"{redirect}?{urlencode(fields, doseq=True)}", timeout=3) as reply:
                    statuses.append(reply.status)
            except HTTPError as exc:
                statuses.append(exc.code)

        def send_callbacks():
            callback({"state": "wrong", "iss": ISSUER, "error": "access_denied"})
            callback({"state": state, "code": "wrong"})
            callback({"state": state, "iss": "https://not-uts.invalid", "code": "wrong"})
            callback({"state": state, "iss": [ISSUER, ISSUER], "code": "wrong"})
            callback({"state": state, "iss": ISSUER, "code": "local-code"})
            try:
                callback({"state": state, "iss": ISSUER, "code": "wrong"})
            finally:
                duplicate_seen.set()

        workers.append(threading.Thread(target=send_callbacks))
        workers[-1].start()
        return True

    monkeypatch.setattr(kilo.oauth.device, "_is_remote_session", lambda: False)
    monkeypatch.setattr(kilo.oauth.device, "_can_open_graphical_browser", lambda: True)
    monkeypatch.setattr(kilo.oauth.pkce.webbrowser, "open", authorize)
    cli("auth", "add", "kilocode", "--type", "oauth", "--label", "My Kilo", "--priority", "0", "--timeout", "3")
    workers[0].join(timeout=3)
    assert statuses == [400, 400, 400, 400, 200, 400]
    assert seen["scope"] == [SCOPE] and seen["client_id"] == [CLIENT_ID]
    assert seen["code_challenge_method"] == ["S256"]
    assert urlsplit(seen["redirect_uri"][0]).hostname == "127.0.0.1"
    form, = kilo.backend.forms("/token")
    digest = hashlib.sha256(form["code_verifier"].encode()).digest()
    assert base64.urlsafe_b64encode(digest).decode().rstrip("=") == seen["code_challenge"][0]
    row, = rows()
    assert (row["label"], row["priority"], row["access_token"], row["source"]) == ("My Kilo", 0, "inference-1", "manual:kilo_uts")


def test_pkce_issuer_bound_submit_rejects_bare_code(kilo):
    cfg = kilo.oauth.pkce.OAuthPKCEConfig(client_id=CLIENT_ID, authorize_url=f"{ISSUER}/authorize",
        token_url=f"{ISSUER}/token", expected_issuer=ISSUER, token_request=lambda _: pytest.fail("Unexpected token POST"))
    session = kilo.oauth.pkce.start_pkce_session("kilocode", cfg)
    with pytest.raises(auth.AuthError, match="state mismatch"):
        session.submit_code("local-code")


def test_device_login_paces_only_pending_and_slow_down(kilo, capsys):
    kilo.backend.device_replies.extend(httpx.Response(400, json={"error": error})
                                      for error in ("authorization_pending", "slow_down"))
    add()
    assert kilo.clock.sleeps == [2, 2, 7]
    assert len(kilo.backend.forms("/token")) == 3
    assert rows()[0]["label"] == "Kilo account"
    output = capsys.readouterr().out
    assert "KILO-TEST" in output and "do-not-show.test" not in output


@pytest.mark.parametrize("reply", [httpx.ReadTimeout("lost response"), httpx.Response(503, json={"error": "authorization_pending"}),
                                    httpx.Response(200, json={"access_token": "wrong"})])
def test_device_login_does_not_repeat_ambiguous_exchange(kilo, reply):
    kilo.backend.device_replies.append(reply)
    with pytest.raises(SystemExit):
        add()
    assert len(kilo.backend.forms("/token")) == 1 and not rows()


def test_auth_list_and_status_do_not_refresh(kilo, capsys):
    add("--label", "Web login")
    cli("auth", "add", "kilocode", "--api-key", "legacy-fixture-key", "--label", "API key")
    change_row(expires_at_ms=1)
    before = auth._auth_file_path().read_bytes()
    cli("auth", "list", "kilocode")
    cli("auth", "status", "kilocode")
    output = capsys.readouterr().out
    assert "Web login" in output and "API key" in output
    assert auth._auth_file_path().read_bytes() == before and len(kilo.backend.forms("/token")) == 1


def test_refresh_cooldown_does_not_replay_or_lease_expired_bearer(kilo, monkeypatch):
    add()
    kilo.backend.refresh_assertion = lambda: rows()[0]["refresh_fence"]["state"] == "posting" or pytest.fail("Missing fence")
    kilo.backend.refresh_reply = httpx.Response(429, json={"error": "temporarily_unavailable"}, headers={"Retry-After": "45"})
    with pytest.raises(SystemExit, match="temporarily unavailable"):
        cli("auth", "refresh", "kilocode")
    assert load_pool("kilocode").select().access_token == "inference-1"
    change_row(expires_at_ms=1)
    assert load_pool("kilocode").select() is None
    cli("auth", "reset", "kilocode")
    with pytest.raises(SystemExit, match="temporarily unavailable"):
        cli("auth", "refresh", "kilocode")
    assert len(kilo.backend.forms("/token")) == 2
    deadline = rows()[0]["refresh_fence"]["deadline"]
    monkeypatch.setattr(time, "time", lambda: deadline + 1)
    kilo.backend.refresh_reply = None
    cli("auth", "refresh", "kilocode")
    assert rows()[0]["access_token"] == "inference-2"


@pytest.mark.parametrize("failure", ["commit", "invalid_grant", "unavailable", "lost_response", "malformed"])
def test_refresh_ambiguity_survives_reset_and_reload(kilo, monkeypatch, failure):
    add()
    save = auth._save_auth_store
    if failure == "commit":
        def fail_rotation(data, **kwargs):
            if data["credential_pool"]["kilocode"][0].get("access_token") == "inference-2":
                raise OSError("fixture final write failure")
            return save(data, **kwargs)
        monkeypatch.setattr(auth, "_save_auth_store", fail_rotation)
    else:
        kilo.backend.refresh_reply = {
            "invalid_grant": httpx.Response(400, json={"error": "invalid_grant"}),
            "unavailable": httpx.Response(503, json={"error": "temporarily_unavailable"}),
            "lost_response": httpx.ReadTimeout("lost"), "malformed": httpx.Response(200, json={}),
        }[failure]
    with pytest.raises(SystemExit, match="Sign in again"):
        cli("auth", "refresh", "kilocode")
    cli("auth", "reset", "kilocode")
    row, = rows()
    assert not row["access_token"] and not row.get("refresh_token")
    assert row["refresh_fence"]["state"] == "reconnect_required"
    with pytest.raises(SystemExit, match="Sign in again"):
        cli("auth", "refresh", "kilocode")
    assert len(kilo.backend.forms("/token")) == 2


def test_refresh_does_not_submit_if_fence_durability_fails(kilo, monkeypatch):
    add()
    fsync = os.fsync

    def fail_directory(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("directory sync failed")
        return fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_directory)
        assert load_pool("kilocode").try_refresh_matching(credential_id=rows()[0]["id"]) is None
    assert len(kilo.backend.forms("/token")) == 1
    cli("auth", "refresh", "kilocode")
    assert rows()[0]["access_token"] == "inference-2"


def _refresh_process(local, entry_id, ready, start, returned):
    profile = get_provider_profile("kilocode")
    oauth = importlib.import_module(profile.auth_handler.__module__)

    def reply(request):
        with httpx.Client(trust_env=False) as local_client:
            return local_client.post(local + request.url.path, content=request.read(), headers={
                "content-type": "application/x-www-form-urlencoded"})

    auth._global_auth_file_path = lambda: None
    oauth._client = lambda: httpx.Client(transport=httpx.MockTransport(reply))
    pool = load_pool("kilocode")
    ready.put(True)
    if start.wait(8):
        entry = pool.try_refresh_matching(credential_id=entry_id, api_key_hint="inference-1")
        returned.put(entry.access_token if entry else None)


def test_refresh_cross_process_posts_once(kilo):
    add()
    backend = kilo.backend

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/token"
            request = httpx.Request("POST", f"{ISSUER}{self.path}", content=self.rfile.read(int(self.headers["Content-Length"])))
            response = backend.send(request)
            self.send_response(response.status_code)
            self.end_headers()
            self.wfile.write(response.content)

    ctx = multiprocessing.get_context("spawn")
    ready, returned, start = ctx.Queue(), ctx.Queue(), ctx.Event()
    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        workers = [ctx.Process(target=_refresh_process, args=(f"http://127.0.0.1:{server.server_port}", rows()[0]["id"],
                   ready, start, returned)) for _ in range(2)]
        try:
            for worker in workers:
                worker.start()
            assert ready.get(timeout=10) and ready.get(timeout=10)
            start.set()
            assert [returned.get(timeout=10) for _ in workers] == ["inference-2", "inference-2"]
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                worker.join(timeout=3)
            server.shutdown()
            thread.join(timeout=3)
    assert len(backend.forms("/token")) == 2


@pytest.mark.parametrize("target", ["index", "id", "label"])
def test_auth_remove_revokes_latest_generation_and_keeps_api_keys(kilo, monkeypatch, target):
    add("--label", "Web login")
    cli("auth", "add", "kilocode", "--api-key", "api-key-fixture")
    row, = rows()
    selected = {"index": "1", "id": row["id"], "label": "Web login"}[target]
    original = kilo.oauth.disconnect_account

    def race(**kwargs):
        cli("auth", "refresh", "kilocode", row["id"])
        return original(**kwargs)

    monkeypatch.setattr(kilo.oauth, "disconnect_account", race)
    cli("auth", "remove", "kilocode", selected)
    assert kilo.backend.forms("/revoke") == [{"token": "refresh-2"}]
    assert not rows() and auth.resolve_api_key_provider_credentials("kilocode")["api_key"] == "api-key-fixture"


@pytest.mark.parametrize("command", [("logout",), ("logout", "--provider", "kilo-gateway"), ("auth", "disconnect", "kilocode")])
def test_logout_detaches_before_remote_revocation(kilo, monkeypatch, capsys, command):
    add()
    cli("auth", "add", "kilocode", "--api-key", "api-key-fixture")
    kilo.backend.revoke_status = 503
    send = kilo.backend.send

    def after_detach(request):
        with auth._auth_store_lock():
            assert not rows()
        return send(request)

    monkeypatch.setattr(kilo.backend, "send", after_detach)
    cli(*command)
    assert "remote revocation was not confirmed" in capsys.readouterr().out
    assert kilo.backend.forms("/revoke") == [{"token": "refresh-1"}]
    assert auth.resolve_api_key_provider_credentials("kilocode")["api_key"] == "api-key-fixture"


@pytest.mark.parametrize("link", [None, "symlink", "hardlink"])
def test_profile_ownership_filters_only_oauth(kilo, tmp_path, monkeypatch, link):
    cli("auth", "add", "kilocode", "--api-key", "root-api-key")
    add()
    root = auth._auth_file_path()
    initial = root.read_bytes()
    with monkeypatch.context() as patch:
        patch.setenv("HERMES_HOME", str(tmp_path / "named"))
        patch.setattr(auth, "_global_auth_file_path", lambda: root)
        named = auth._auth_file_path()
        named.parent.mkdir(exist_ok=True)
        if link == "symlink":
            named.symlink_to(root)
        elif link == "hardlink":
            os.link(root, named)
        assert not rows() and not any(row.auth_type == "oauth" for row in load_pool("kilocode").entries())
        cli("logout", "--provider", "kilocode")
        assert auth.resolve_api_key_provider_credentials("kilocode")["api_key"] == "root-api-key"
    assert root.read_bytes() == initial and not kilo.backend.forms("/revoke")


def test_profile_new_oauth_login_is_independent(kilo, tmp_path, monkeypatch):
    add()
    root = auth._auth_file_path()
    with monkeypatch.context() as patch:
        patch.setenv("HERMES_HOME", str(tmp_path / "named"))
        patch.setattr(auth, "_global_auth_file_path", lambda: root)
        add("--label", "Named only")
        assert [row["label"] for row in rows()] == ["Named only"]
        cli("logout", "--provider", "kilocode")
        assert not rows()
    assert kilo.backend.forms("/revoke") == [{"token": "refresh-2"}]
    assert rows()[0]["refresh_token"] == "refresh-1"


def test_runtime_fallback_counts_oauth_only_when_committed(kilo):
    from agent.route_binding import resolve_route_entry_client

    add()
    route = resolve_route_entry_client({}, "kilocode", MODEL)
    assert route.client is not None
    assert rows()[0]["request_count"] == 0
    route.pool_choice.commit()
    assert rows()[0]["request_count"] == 1


def test_runtime_scopes_recovery_and_never_uses_oauth_on_proxy(kilo):
    add()
    with pytest.raises(auth.AuthError, match="KILOCODE_API_KEY"):
        resolve_runtime_provider(requested="kilocode", explicit_base_url="https://proxy.invalid/v1")
    cli("auth", "add", "kilocode", "--api-key", "legacy-fixture-key")
    api = resolve_runtime_provider(requested="kilocode")
    assert api["base_url"] == LEGACY and api["api_key"] == "legacy-fixture-key"
    assert {row.auth_type for row in api["credential_pool"].entries()} == {"api_key"}
    rt = resolve_runtime_provider(requested="kilocode", explicit_base_url=GATEWAY)
    assert rt["base_url"] == GATEWAY and rt["api_key"] == "inference-1"
    assert {row.auth_type for row in rt["credential_pool"].entries()} == {"oauth"}
    assert kilo.profile.create_client(api_key=api["api_key"], base_url=api["base_url"]) is None


@pytest.fixture
def gateway(kilo, monkeypatch):
    captured, replies = [], deque()
    sync_init, async_init = httpx.Client.__init__, httpx.AsyncClient.__init__

    def send(request):
        assert request.url.host == "ai-gateway.kilo.ai"
        captured.append(request)
        if replies:
            return replies.popleft()
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "fixture inference"}}]})

    def args(kwargs):
        if "transport" in kwargs:
            return kwargs
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return {**kwargs, "transport": httpx.MockTransport(send)}

    monkeypatch.setattr(httpx.Client, "__init__", lambda self, *a, **kw: sync_init(self, *a, **args(kw)))
    monkeypatch.setattr(httpx.AsyncClient, "__init__", lambda self, *a, **kw: async_init(self, *a, **args(kw)))
    return captured, replies


def test_wire_and_banner_guard_sync_and_async(kilo, gateway, monkeypatch, capsys):
    from agent import agent_init, auxiliary_client as aux

    captured, replies = gateway
    add()
    key = rows()[0]["access_token"]
    kwargs = {"api_key": key, "base_url": GATEWAY}
    agent = SimpleNamespace(provider="kilocode", model=MODEL, base_url=GATEWAY, quiet_mode=False,
                            _create_openai_client=lambda options, **_: kilo.profile.create_client(**options))
    monkeypatch.setattr(agent_init, "_explicit_client_kwargs", lambda *_: dict(kwargs))
    monkeypatch.setattr(agent_init, "_apply_openai_header_policy", lambda *_: None)
    agent_init._init_openai_client(agent, key, GATEWAY, None, None)
    output = capsys.readouterr().out
    assert "Authentication: OAuth" in output and "inference" not in output
    headers = {"aUtHoRiZaTiOn": "Bearer injected", "x-Kilocode-organizationid": "fixture-org"}
    agent.client.chat.completions.create(model=MODEL, messages=[], extra_headers=headers)

    async def call():
        client, _ = aux._to_async_client(agent.client, MODEL)
        async with client:
            await client.chat.completions.create(model=MODEL, messages=[], extra_headers=headers)

    asyncio.run(call())
    assert len(captured) == 2
    assert all(r.headers["authorization"] == "Bearer inference-1" and "x-kilocode-organizationid" not in r.headers for r in captured)
    with pytest.raises(RuntimeError, match="incorrectly routed"):
        kilo.profile.create_client(api_key=key, base_url="http://proxy.invalid/v1")
    replies.append(httpx.Response(302, headers={"Location": "https://elsewhere.invalid/capture"}))
    with pytest.raises(APIConnectionError):
        agent.client.chat.completions.create(model=MODEL, messages=[])
    assert len(captured) == 3


def test_wire_preserves_legacy_api_key_and_organization_header(kilo, monkeypatch):
    from agent import auxiliary_client as aux

    cli("auth", "add", "kilocode", "--api-key", "legacy-fixture-key")
    requests = []

    def send(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": []})

    monkeypatch.setattr(aux, "_openai_http_client_kwargs", lambda *_a, **_kw: {
        "http_client": httpx.Client(transport=httpx.MockTransport(send))})
    client, _ = aux.resolve_provider_client("kilocode", MODEL)
    client.chat.completions.create(model=MODEL, messages=[], extra_headers={"X-KiloCode-OrganizationId": "fixture-org"})
    sent, = requests
    assert str(sent.url) == f"{LEGACY}/chat/completions"
    assert sent.headers["authorization"] == "Bearer legacy-fixture-key"
    assert sent.headers["x-kilocode-organizationid"] == "fixture-org"


def test_auxiliary_refreshes_cache_replaces_failed_row_and_stops_on_403(kilo, gateway):
    from agent import auxiliary_client as aux

    captured, replies = gateway
    add()
    cached, _ = aux._get_cached_client("kilocode", MODEL)
    change_row(expires_at_ms=1)
    renewed, _ = aux._get_cached_client("kilocode", MODEL)
    assert renewed is not cached and renewed.api_key == "inference-2"
    add()  # a sibling must not receive the 401 refresh
    failed_id = rows()[0]["id"]
    replies.append(httpx.Response(401, json={"error": {"message": "expired"}}))
    aux.call_llm(provider="kilocode", model=MODEL, base_url=GATEWAY, api_key="inference-2", messages=[])
    assert [r.headers["authorization"] for r in captured] == ["Bearer inference-2", "Bearer inference-4"]
    assert [(row["id"], row["access_token"]) for row in rows() if row["id"] == failed_id] == [(failed_id, "inference-4")]
    assert kilo.backend.forms("/token")[-1]["refresh_token"] == "refresh-2"
    replies.append(httpx.Response(403, json={"error": {"message": "organization access denied"}}))
    with pytest.raises(PermissionDeniedError):
        aux.call_llm(provider="kilocode", model=MODEL, messages=[])
    assert len(captured) == 3 and len(kilo.backend.forms("/token")) == 4
    client, _ = aux.resolve_provider_client("auto", MODEL, main_runtime={
        "provider": "kilocode", "model": MODEL, "base_url": GATEWAY, "api_key": "inference-2"})
    assert client is None


def test_metadata_excludes_current_and_rotated_out_bearers(kilo):
    from agent.model_metadata_auth import probe_headers

    add()
    payload = base64.urlsafe_b64encode(json.dumps({"iss": ISSUER, "aud": ["kilo-gateway"]}).encode()).decode().rstrip("=")
    for key in (rows()[0]["access_token"], f"header.{payload}.signature"):
        assert not probe_headers(key, "https://proxy.invalid/v1")
    assert probe_headers("legacy-fixture-key", LEGACY)["Authorization"] == "Bearer legacy-fixture-key"
