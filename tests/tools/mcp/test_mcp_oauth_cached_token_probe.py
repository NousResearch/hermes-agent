"""The startup "do we have cached OAuth tokens?" gate must not read an existing token file as absent.

Regression for #166248: ``Path.exists()`` reports any ``stat()`` failure as False on Python 3.14+,
so a token file the gateway user could not inspect (token directory owned by another user,
EACCES) parked every signed-in OAuth MCP server at boot with "no cached tokens found" and told the
operator to sign in again. The gate now distinguishes absent from unreadable, the same rule
``_read_json`` already follows for the token and client files.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import contextmanager

import pytest

from tools.mcp.auth import HermesTokenStorage, MCPOAuthManager, OAuthNonInteractiveError, suppress_interactive_oauth
from tools.mcp.auth.coordinator import _ProviderEntry

pytest.importorskip("mcp.client.auth.oauth2")
from mcp.shared.auth import OAuthToken

pytestmark = [
    pytest.mark.platforms("linux", "macos"),
    pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root stats inside mode-000 dirs"),
]


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


@contextmanager
def _locked(directory):
    """Make *directory* untraversable, as a token dir owned by another user is to the gateway."""
    mode = directory.stat().st_mode
    directory.chmod(0)
    try:
        yield
    finally:
        directory.chmod(mode)


def _signed_in(home, server: str) -> HermesTokenStorage:
    storage = HermesTokenStorage(server, hermes_home=home)
    asyncio.run(storage.set_tokens(OAuthToken(access_token="at-1", token_type="Bearer", expires_in=3600)))
    return storage


def test_has_cached_tokens_raises_for_an_existing_token_file_it_cannot_inspect(home) -> None:
    storage = _signed_in(home, "sheets")
    assert storage.has_cached_tokens() is True
    with _locked(storage._tokens_path().parent):
        with pytest.raises(PermissionError):
            storage.has_cached_tokens()
    assert HermesTokenStorage("never_signed_in", hermes_home=home).has_cached_tokens() is False


def _build(home, server: str):
    entry = _ProviderEntry(server_url="https://mcp.example/mcp", oauth_config={})
    with suppress_interactive_oauth():
        return MCPOAuthManager()._build_provider(server, entry, str(home))


def test_unattended_build_does_not_report_an_unreadable_token_file_as_never_signed_in(home) -> None:
    storage = _signed_in(home, "sheets")
    with _locked(storage._tokens_path().parent):
        with pytest.raises(PermissionError) as raised:
            _build(home, "sheets")
    assert not isinstance(raised.value, OAuthNonInteractiveError)
    assert _build(home, "sheets") is not None  # readable again: the provider builds


def test_unattended_build_names_the_token_path_it_looked_for(home) -> None:
    with pytest.raises(OAuthNonInteractiveError) as raised:
        _build(home, "gmail")
    assert str(HermesTokenStorage("gmail", hermes_home=home)._tokens_path()) in str(raised.value)


def test_unreadable_token_dir_keeps_a_public_portable_server_unauthenticated(home) -> None:
    """An uninspectable ``mcp-tokens/`` is no evidence of a sign-in: a portable server with no auth
    of its own keeps its public connection, while an explicitly configured OAuth server still
    surfaces the ``OSError`` (transient) instead of being parked as never signed in."""
    from hermes_cli.mcp_config import apply_portable_server_overrides

    storage = _signed_in(home, "sheets")
    with _locked(storage._tokens_path().parent):
        entry = apply_portable_server_overrides("public", {"url": "https://public.example/mcp"}, {})
        assert entry.get("auth") is None
        with pytest.raises(PermissionError) as raised:
            _build(home, "sheets")
    assert not isinstance(raised.value, OAuthNonInteractiveError)
    # Positive evidence of a saved token still infers OAuth on a portable server.
    entry = apply_portable_server_overrides("sheets", {"url": "https://mcp.example/mcp"}, {})
    assert entry["auth"] == "oauth"
