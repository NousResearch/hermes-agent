"""Tests for the headless client_credentials (M2M) MCP OAuth grant.

Covers ``oauth.grant: client_credentials`` in ``tools/mcp_oauth_client_credentials.py`` and its
wiring in ``tools/mcp_oauth_manager.py`` and ``tools/mcp_tool_handlers.py``: the MCP SDK's headless
``ClientCredentialsOAuthProvider``, so a daemon can authenticate to an OAuth-fronted MCP gateway
with no browser, no callback, and no interactive re-auth.
"""

from __future__ import annotations

import inspect
import json
import warnings

import pytest

pytest.importorskip("mcp.client.auth.extensions.client_credentials")
from mcp.client.auth.extensions.client_credentials import ClientCredentialsOAuthProvider

from tools import mcp_oauth as mo
from tools import mcp_oauth_client_credentials as cc
from tools import mcp_oauth_manager as mgr

_SDK_PARAMS = inspect.signature(ClientCredentialsOAuthProvider.__init__).parameters
needs_issuer_support = pytest.mark.skipif("issuer" not in _SDK_PARAMS, reason="SDK predates issuer (mcp<2.3)")


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))


@pytest.fixture
def reset_manager():
    """Isolate the process-global MCPOAuthManager singleton on both sides, so entries registered
    here never leak into the rest of the session."""
    mgr.reset_manager_for_tests()
    yield
    mgr.reset_manager_for_tests()


def _cfg(**over):
    cfg = {"grant": "client_credentials", "client_id": "mcp-gateway", "client_secret": "s3cr3t", "scope": "profile"}
    cfg.update(over)
    return cfg


def _build(**over):
    return cc.build_client_credentials_provider("gw", "https://gw/mcp", _cfg(**over))


class TestIsM2MGrant:
    def test_client_credentials_selected(self):
        assert cc.is_m2m_grant({"grant": "client_credentials"}) is True

    def test_case_and_whitespace_insensitive(self):
        assert cc.is_m2m_grant({"grant": " Client_Credentials "}) is True

    def test_non_m2m_grants(self):
        # Spelling out the interactive grant is allowed: it means "the default".
        assert cc.is_m2m_grant({"grant": "authorization_code"}) is False
        assert cc.is_m2m_grant({"client_id": "x"}) is False
        assert cc.is_m2m_grant(None) is False
        assert cc.is_m2m_grant({}) is False

    @pytest.mark.parametrize("bad", ["client-credentials", "clientcredentials", "private_key_jwt", "device_code"])
    def test_unknown_grant_raises_instead_of_falling_back(self, bad):
        """A typo must not silently become the interactive flow: that would answer a headless
        deployment with "run `hermes mcp login` interactively first"."""
        with pytest.raises(ValueError, match="Unknown MCP OAuth grant"):
            cc.is_m2m_grant({"grant": bad})


class TestSdkKwargs:
    """The SDK's constructor keywords differ by generation: mcp 1.x took ``scopes=``, 2.0 renamed it
    ``scope=``, 2.3 added ``issuer=``. A wrong keyword is a TypeError at construction, so on a
    headless deployment every M2M server would fail at startup; these pins make an SDK bump a test
    failure instead."""

    def test_scope_keyword_follows_the_installed_signature(self):
        expected = "scopes" if "scopes" in _SDK_PARAMS else "scope"
        assert cc._sdk_kwargs("profile", None) == {expected: "profile"}
        assert expected in _SDK_PARAMS

    def test_none_scope_is_still_passed_through(self):
        assert list(cc._sdk_kwargs(None, None).values()) == [None]

    @needs_issuer_support
    def test_issuer_is_passed_when_configured(self):
        assert cc._sdk_kwargs(None, "https://as.example")["issuer"] == "https://as.example"

    def test_issuer_on_an_sdk_without_support_is_refused(self, monkeypatch):
        """A pin the SDK cannot enforce must fail, not be dropped: dropping it would send the
        credentials wherever discovery leads, which is what the operator asked to prevent."""

        def legacy_init(self, server_url, storage, client_id, client_secret,
                        token_endpoint_auth_method="client_secret_basic", scope=None):
            raise AssertionError("signature only")

        monkeypatch.setattr(cc.ClientCredentialsOAuthProvider, "__init__", legacy_init)
        with pytest.raises(cc.OAuthGrantUnavailableError, match=r"mcp>=2\.3"):
            cc._sdk_kwargs(None, "https://as.example")
        assert "issuer" not in cc._sdk_kwargs(None, None)


class TestClientCredentials:
    def test_builds_headless_provider(self):
        p = _build()
        assert isinstance(p, ClientCredentialsOAuthProvider)
        assert p.context.client_metadata.grant_types == ["client_credentials"]
        assert p.context.client_metadata.scope == "profile"
        assert p._fixed_client_info.client_id == "mcp-gateway"
        assert p._fixed_client_info.client_secret == "s3cr3t"
        # Headless: built with no redirect/callback handlers.
        assert p.context.redirect_handler is None
        assert p.context.callback_handler is None

    def test_configured_scope_is_kept_for_the_exchange(self):
        p = _build(scope="gateway.read gateway.write")
        assert p.context.client_metadata.scope == "gateway.read gateway.write"
        assert p._configured_scope == "gateway.read gateway.write"

    def test_default_auth_method_is_basic(self):
        assert _build().context.client_metadata.token_endpoint_auth_method == "client_secret_basic"

    def test_auth_method_override(self):
        p = _build(token_endpoint_auth_method="client_secret_post")
        assert p.context.client_metadata.token_endpoint_auth_method == "client_secret_post"

    def test_missing_client_secret_raises(self):
        cfg = _cfg()
        del cfg["client_secret"]
        with pytest.raises(ValueError, match="client_secret"):
            cc.build_client_credentials_provider("gw", "https://gw/mcp", cfg)

    def test_missing_client_id_raises(self):
        cfg = _cfg()
        del cfg["client_id"]
        with pytest.raises(ValueError, match="client_id"):
            cc.build_client_credentials_provider("gw", "https://gw/mcp", cfg)

    @pytest.mark.parametrize("bad", ["mtls", "private_key_jwt", "none"])
    def test_bad_auth_method_raises(self, bad):
        """Matched on Hermes' own wording: pydantic rejects some values too, with the field name in
        its message, so a loose match would pass with our check deleted. ``private_key_jwt`` and
        ``none`` pass pydantic, so only our check can reject them."""
        with pytest.raises(ValueError, match=r"must be one of client_secret_basic, client_secret_post"):
            _build(token_endpoint_auth_method=bad)

    def test_unresolved_env_placeholder_is_rejected(self):
        """An unset ${VAR} survives interpolation as a truthy literal; sent as the secret it would
        disclose the variable name off-host for an opaque invalid_client."""
        with pytest.raises(ValueError, match="unresolved placeholder"):
            _build(client_secret="${MCP_GW_CLIENT_SECRET}")

    @pytest.mark.parametrize("flow", ["device", "DEVICE", "anything"])
    def test_interactive_flow_with_the_headless_grant_is_refused(self, flow):
        with pytest.raises(ValueError, match="does not apply to grant 'client_credentials'"):
            _build(flow=flow)

    @pytest.mark.parametrize("flow", [None, "", "browser"])
    def test_default_flow_is_accepted(self, flow):
        """``hermes mcp login`` injects ``flow: browser`` into the probe config of every server."""
        assert isinstance(_build(flow=flow), ClientCredentialsOAuthProvider)

    @needs_issuer_support
    def test_issuer_reaches_the_sdk(self):
        assert _build(issuer=" https://as.example/ ")._issuer == "https://as.example/"

    @needs_issuer_support
    def test_without_issuer_the_sdk_deprecation_warning_is_not_hidden(self):
        """Without a pin the MCP server decides where the secret goes: the operator should hear it."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _build()
        assert any("Omitting `issuer`" in str(w.message) for w in caught)

    def test_raises_when_sdk_extension_missing(self, monkeypatch):
        """Fail loudly, never return None: None would connect with no Authorization header, which
        fails later and further away or "succeeds" against a server listing tools unauthenticated.
        The provider class only exists when the extension imported, so deleting it makes a
        mis-ordered guard raise NameError instead of our error."""
        monkeypatch.setattr(cc, "_AVAILABLE", False)
        monkeypatch.delattr(cc, "HermesClientCredentialsProvider", raising=False)
        with pytest.raises(cc.OAuthGrantUnavailableError, match=r"mcp>=1\.26\.0"):
            _build()


class TestTokenRequestUserAgent:
    """Token requests are built by hand and sent through ``client.send()``, so they carry no client
    default headers; WAF-fronted authorization servers answer 403 to a POST without a User-Agent."""

    async def _exchange(self, provider):
        from mcp.shared.auth import OAuthMetadata
        provider.context.oauth_metadata = OAuthMetadata.model_validate({
            "issuer": "https://as.example", "authorization_endpoint": "https://as.example/authorize",
            "token_endpoint": "https://as.example/token", "response_types_supported": ["code"]})
        return await provider._exchange_token_client_credentials()

    @pytest.mark.asyncio
    async def test_default_user_agent(self):
        from tools.mcp_oauth_provider import DEFAULT_AUTH_REQUEST_USER_AGENT
        request = await self._exchange(_build())
        assert request.headers["User-Agent"] == DEFAULT_AUTH_REQUEST_USER_AGENT

    @pytest.mark.asyncio
    async def test_configured_user_agent_wins(self):
        request = await self._exchange(_build(user_agent="Gateway-Client/2"))
        assert request.headers["User-Agent"] == "Gateway-Client/2"


class TestManagerWiring:
    def test_build_provider_skips_the_interactivity_gate(self, monkeypatch):
        """The browser path raises OAuthNonInteractiveError without a TTY or cached tokens; the
        headless grant exists precisely for that environment."""
        monkeypatch.setattr(mo, "_is_interactive", lambda: False)
        entry = mgr._ProviderEntry(server_url="https://gw/mcp", oauth_config=_cfg())
        provider = mgr.get_manager()._build_provider("gw", entry)
        assert type(provider) is cc.HermesClientCredentialsProvider

    def test_missing_sdk_auth_support_raises_rather_than_returning_none(self, monkeypatch):
        """The manager returns None when the SDK's OAuth module is missing, and None means
        "connect without auth". The headless grant must be dispatched before that check."""
        monkeypatch.setattr(mgr, "_HERMES_PROVIDER_CLS", None)
        monkeypatch.setattr(cc, "_AVAILABLE", False)
        entry = mgr._ProviderEntry(server_url="https://gw/mcp", oauth_config=_cfg())
        with pytest.raises(cc.OAuthGrantUnavailableError):
            mgr.get_manager()._build_provider("gw", entry)

    def test_is_m2m(self, monkeypatch, reset_manager):
        """Register through the public path, then read back. Seeding ``_entries`` directly would
        only prove ``is_m2m`` agrees with itself about the ``_key`` layout."""
        monkeypatch.setattr(mo, "_is_interactive", lambda: True)
        manager = mgr.get_manager()
        manager.get_or_build_provider("gw", "https://gw/mcp", _cfg())
        manager.get_or_build_provider("browser", "https://b/mcp", {"client_id": "x"})
        assert manager.is_m2m("gw") is True
        assert manager.is_m2m("browser") is False
        assert manager.is_m2m("never-seen") is False


class TestAuthFailureMessage:
    """Through the real recovery handler, for servers registered the normal way: what matters is
    that ``_handle_auth_error_and_retry`` asks the manager and picks the message from the answer."""

    def _needs_reauth(self, monkeypatch, server):
        from mcp.client.auth import OAuthTokenError
        from tools import mcp_tool_handlers as handlers
        monkeypatch.setattr(handlers._loop, "_run_on_mcp_loop", lambda *_a, **_k: False)
        return json.loads(handlers._handle_auth_error_and_retry(
            server, OAuthTokenError("rejected"), lambda: None, "call_tool"))

    @pytest.fixture
    def servers(self, monkeypatch, reset_manager):
        monkeypatch.setattr(mo, "_is_interactive", lambda: True)
        manager = mgr.get_manager()
        manager.get_or_build_provider("gw", "https://gw/mcp", _cfg())
        manager.get_or_build_provider("browser", "https://b/mcp", {"client_id": "x"})

    def test_m2m_message_points_at_the_credentials(self, monkeypatch, servers):
        payload = self._needs_reauth(monkeypatch, "gw")
        assert payload["needs_reauth"] is True
        assert payload["m2m"] is True
        assert "credential or configuration issue" in payload["error"]
        # A fresh mint produces the same rejected token: never send the model down a re-auth path.
        assert "Re-authenticating will NOT help" in payload["error"]
        assert "hermes mcp login" not in payload["error"]

    def test_interactive_message_still_prompts_login(self, monkeypatch, servers):
        payload = self._needs_reauth(monkeypatch, "browser")
        assert "m2m" not in payload
        assert "hermes mcp login browser" in payload["error"]


class TestTokenEndpoint:
    """``oauth.token_endpoint`` receives the client secret, so where it may point is checked up
    front, and it cannot be combined with ``issuer``, whose check applies to discovered metadata."""

    @pytest.mark.parametrize("url", [
        "https://api.example/oauth/token",
        "http://localhost:8080/token",
        "http://127.0.0.1:8080/token",
        "http://[::1]:8080/token",
    ])
    def test_accepted(self, url):
        p = _build(token_endpoint=url)
        assert p._get_token_endpoint() == url

    @pytest.mark.parametrize("url", [
        "http://api.example/oauth/token",  # plain http off loopback would expose the secret
        "https:///oauth/token",
        "ftp://api.example/token",
        "api.example/oauth/token",
        "http://localhost.evil.example/token",
    ])
    def test_rejected(self, url):
        with pytest.raises(ValueError, match="must be an https:// URL"):
            _build(token_endpoint=url)

    def test_unset_keeps_discovery(self):
        from mcp.shared.auth import OAuthMetadata
        p = _build()
        p.context.oauth_metadata = OAuthMetadata.model_validate({
            "issuer": "https://as.example", "authorization_endpoint": "https://as.example/authorize",
            "token_endpoint": "https://as.example/token", "response_types_supported": ["code"]})
        assert p._get_token_endpoint() == "https://as.example/token"

    @pytest.mark.parametrize("url", ["https://user:hunter2@api.example/oauth/token",
                                     "https://hunter2@api.example/oauth/token"])
    def test_userinfo_is_rejected_without_echoing_it(self, url):
        with pytest.raises(ValueError, match="must not carry userinfo") as excinfo:
            _build(token_endpoint=url)
        assert "hunter2" not in str(excinfo.value)

    def test_issuer_and_token_endpoint_are_mutually_exclusive(self):
        with pytest.raises(ValueError, match="not both"):
            _build(issuer="https://as.example", token_endpoint="https://api.example/oauth/token")

    @needs_issuer_support
    def test_token_endpoint_silences_the_sdk_issuer_warning(self):
        """The warning says the MCP server decides where the credentials go, which a configured
        token endpoint makes untrue."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _build(token_endpoint="https://api.example/oauth/token")
        assert not any("Omitting `issuer`" in str(w.message) for w in caught)

    def test_retarget_rewrites_host_and_keeps_the_body(self):
        from tools.mcp_tool import sdk_httpx
        httpx = sdk_httpx()
        original = httpx.Request("POST", "https://discovered.example/token", data={"grant_type": "refresh_token"},
                                 headers={"Authorization": "Basic abc"})
        moved = cc._retarget(original, "https://api.example/oauth/token")
        assert str(moved.url) == "https://api.example/oauth/token"
        assert moved.headers["host"] == "api.example"
        assert moved.headers["authorization"] == "Basic abc"
        assert moved.content == original.content
