"""MCP OAuth tokens stay with the server URL they were granted for.

Token files are keyed by the configured server name, and that name survives an edit of the server's
``url``. A grant made at one URL must not be attached to requests to the URL the name points at now.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("mcp.client.auth.oauth2")
import httpx
from mcp.shared.auth import OAuthToken

from hermes_cli import mcp_config
from tools.mcp.auth import storage as storage_module
from tools.mcp.auth import OAuthNonInteractiveError, force_interactive_oauth, suppress_interactive_oauth
from tools.mcp.auth.coordinator import MCPOAuthManager, prepare_oauth_config
from tools.mcp.auth.storage import HermesTokenStorage

URL_A = "https://reports-a.example/mcp"
URL_B = "https://reports-b.example/mcp"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _provider(url: str, *, attended: bool = True):
    """A provider as a fresh process builds it for ``mcp_servers.reports`` at *url*: attended (a user
    is present to sign in, as in the desktop app) or unattended (a gateway)."""
    with force_interactive_oauth() if attended else suppress_interactive_oauth():
        return MCPOAuthManager().get_or_build_provider("reports", url, {})


def _first_request_auth(provider, url: str) -> str | None:
    async def run():
        flow = provider.async_auth_flow(httpx.Request("POST", url))
        request = await flow.__anext__()
        await flow.aclose()
        return request.headers.get("authorization")
    return asyncio.run(run())


def _sign_in(url: str, access_token: str) -> None:
    """What a completed sign-in at *url* leaves on disk: the tokens, written by the storage the
    provider for that URL is built with."""
    _cfg, storage = prepare_oauth_config("reports", url, {})
    asyncio.run(storage.set_tokens(
        OAuthToken(access_token=access_token, token_type="Bearer", expires_in=3600)))


def test_grant_made_at_one_url_is_not_sent_after_the_server_moves_to_another(home) -> None:
    _sign_in(URL_A + "/", "tok-A")

    assert _first_request_auth(_provider(URL_B), URL_B) is None
    # The grant is kept for the URL it belongs to (a trailing slash is the same URL).
    assert _first_request_auth(_provider(URL_A), URL_A) == "Bearer tok-A"


@pytest.mark.parametrize("url", [
    "https://REPORTS-A.example/mcp",
    "https://reports-a.example:443/mcp",
    "HTTPS://reports-a.example/mcp/",
])
def test_equivalent_urls_reuse_the_grant(home, url):
    _sign_in(URL_A, "saved")
    assert _first_request_auth(_provider(url, attended=False), url) == "Bearer saved"
    assert mcp_config.apply_portable_server_overrides("reports", {"url": url}, {})["auth"] == "oauth"


def test_existing_url_record_normalizes_only_the_origin_and_path_slash(home):
    _sign_in(URL_A, "saved")
    path = HermesTokenStorage("reports")._tokens_path()
    record = json.loads(path.read_text())
    record["hermes_resource"] = "HTTPS://Reports-A.example:443/mcp/?a=1/"
    path.write_text(json.dumps(record))
    same = URL_A + "?a=1/"
    assert _first_request_auth(_provider(same, attended=False), same) == "Bearer saved"
    assert _first_request_auth(_provider(same[:-1]), same[:-1]) is None


@pytest.mark.parametrize("url", [URL_B, "https://reports-a.example:8443/mcp", URL_A.upper(), URL_A + "?a=1/"])
def test_distinct_resources_do_not_reuse_the_grant(home, url):
    _sign_in(URL_A, "saved")
    assert _first_request_auth(_provider(url), url) is None
    assert "auth" not in mcp_config.apply_portable_server_overrides("reports", {"url": url}, {})


def test_unattended_start_after_a_url_change_asks_for_a_login(home) -> None:
    _sign_in(URL_A, "tok-A")

    with pytest.raises(OAuthNonInteractiveError):
        _provider(URL_B, attended=False)
    assert _provider(URL_A, attended=False) is not None


def test_token_file_from_before_the_url_record_adopts_its_first_url(home) -> None:
    asyncio.run(HermesTokenStorage("reports").set_tokens(
        OAuthToken(access_token="tok-legacy", token_type="Bearer", expires_in=3600)))

    assert _first_request_auth(_provider(URL_A), URL_A) == "Bearer tok-legacy"
    assert _first_request_auth(_provider(URL_B), URL_B) is None


def test_adopting_an_old_token_file_keeps_its_expiry(home) -> None:
    """Token files from before ``expires_at`` was written date ``expires_in`` from the file's mtime;
    recording the URL on such a file must not restart the token's lifetime."""
    storage = HermesTokenStorage("reports")
    asyncio.run(storage.set_tokens(OAuthToken(access_token="tok-old", token_type="Bearer", expires_in=3600)))
    path = storage._tokens_path()
    data = json.loads(path.read_text())
    data.pop("expires_at")
    path.write_text(json.dumps(data))
    two_hours_ago = time.time() - 7200
    os.utime(path, (two_hours_ago, two_hours_ago))

    _cfg, bound = prepare_oauth_config("reports", URL_A, {})
    assert [asyncio.run(bound.get_tokens()).expires_in for _ in range(2)] == [0, 0]


@pytest.mark.parametrize("remove", [False, True], ids=["replacement", "removal"])
def test_legacy_adoption_reads_the_current_record_under_lock(home, monkeypatch, remove):
    writer = HermesTokenStorage("reports")
    asyncio.run(writer.set_tokens(OAuthToken(access_token="old", token_type="Bearer")))
    _, reader = prepare_oauth_config("reports", URL_A, {})
    lock = reader._binding_lock

    def change_before_lock():
        if remove:
            writer.remove()
        else:
            with ThreadPoolExecutor() as pool:
                pool.submit(_sign_in, URL_A, "new").result()
        return lock()

    monkeypatch.setattr(reader, "_binding_lock", change_before_lock)
    current = asyncio.run(reader.get_tokens())
    assert (current.access_token if current else None) == (None if remove else "new")


@pytest.mark.parametrize("remove", [False, True], ids=["sign-in", "removal"])
def test_legacy_adoption_preserves_concurrent_sign_in_or_removal(home, monkeypatch, remove):
    asyncio.run(HermesTokenStorage("reports").set_tokens(OAuthToken(access_token="old", token_type="Bearer")))
    _, reader = prepare_oauth_config("reports", URL_A, {})
    _, writer = prepare_oauth_config("reports", URL_A, {})
    # With a binding already recorded, removal needs no separate evidence write.
    writer.bind_configured_client("reports", "https://issuer.example")
    write, lock = storage_module._write_json, writer._binding_lock
    ready = threading.Event()
    started = threading.Event()

    def pause_adoption(path, data):
        if data.get("access_token") == "old":
            ready.set()
            assert started.wait(5)
        write(path, data)

    def entering_lock():
        started.set()
        return lock()

    monkeypatch.setattr(storage_module, "_write_json", pause_adoption)
    monkeypatch.setattr(writer, "_binding_lock", entering_lock)
    with ThreadPoolExecutor() as pool:
        read = pool.submit(asyncio.run, reader.get_tokens())
        read.add_done_callback(lambda _: ready.set())  # no migration on older versions
        assert ready.wait(5)
        try:
            if remove:
                writer.remove()
            else:
                asyncio.run(writer.set_tokens(OAuthToken(access_token="new", token_type="Bearer")))
        finally:
            started.set()
        read.result()
    current = asyncio.run(reader.get_tokens())
    assert (current.access_token if current else None) == (None if remove else "new")


def test_portable_oauth_inference_follows_the_server_url(home):
    _sign_in(URL_A, "saved")
    overrides = mcp_config.apply_portable_server_overrides
    assert "auth" not in overrides("reports", {"url": URL_B}, {})
    assert overrides("reports", {"url": URL_A + "/"}, {})["auth"] == "oauth"
    assert overrides("reports", {"url": URL_B, "auth": "oauth"}, {})["auth"] == "oauth"
