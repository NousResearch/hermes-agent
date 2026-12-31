"""Tests for SSRF protection in url_safety module."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import httpx

from utils.url_safety import (
    is_safe_url,
    async_is_safe_url,
    is_always_blocked_url,
    normalize_url_for_request,
    redirect_target_from_response,
    DEFAULT_USER_AGENT,
    create_ssrf_safe_async_client,
    create_ssrf_safe_client,
    SSRFConnectionBlocked,
    _SSRFGuardedAsyncNetworkBackend,
    _MAX_SSRF_CONNECT_IPS,
    _resolved_http_connect_ips,
    _is_blocked_ip,
    _global_allow_private_urls,
    _reset_allow_private_cache,
)

import ipaddress
import pytest


def _resolves_to(*ips):
    """Patch ``socket.getaddrinfo`` so any hostname resolves to *ips*.

    The address family field is unused by url_safety (it reads ``sockaddr[0]``
    only), so one shape works for both IPv4 and IPv6 answers.
    """
    return patch(
        "socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ips
        ],
    )


class TestNormalizeUrlForRequest:
    @pytest.mark.parametrize("raw, expected", [
        # non-ASCII path is percent-encoded
        ("https://wttr.in/Köln", "https://wttr.in/K%C3%B6ln"),
        # existing escapes are preserved (idempotent)
        ("https://wttr.in/K%C3%B6ln", "https://wttr.in/K%C3%B6ln"),
        # hostname is IDNA-encoded
        ("https://münich.example/Köln", "https://xn--mnich-kva.example/K%C3%B6ln"),
    ])
    def test_encodes_url_parts(self, raw, expected):
        assert normalize_url_for_request(raw) == expected


    def test_does_not_collapse_embedded_scheme_separator_in_query(self):
        assert (
            normalize_url_for_request("https://example.com/r?next=https:// evil.example")
            == "https://example.com/r?next=https://%20evil.example"
        )


class TestIsSafeUrl:
    def test_public_url_allowed(self):
        with _resolves_to("93.184.216.34"):
            assert is_safe_url("https://example.com/image.png") is True

    @pytest.mark.parametrize("url", [
        "ftp://example.com/file.txt",  # only http/https allowed for fetch tools
        "example.com/path",            # bare host/path is ambiguous
        "http://",                     # no hostname
        "",                            # empty
    ])
    def test_unusable_urls_blocked(self, url):
        assert is_safe_url(url) is False

    @pytest.mark.parametrize("ip, url", [
        ("127.0.0.1", "http://localhost:8080/secret"),
        ("10.0.0.1", "http://internal-service.local/api"),
        ("::1", "http://[::1]:8080/"),
        ("fec0::1", "http://site-local.example/"),  # IPv6 special-use the stdlib calls global
    ])
    def test_private_and_loopback_targets_blocked(self, ip, url):
        with _resolves_to(ip):
            assert is_safe_url(url) is False

    def test_dns_failure_blocked(self, monkeypatch):
        """DNS failures fail closed — block the request (no proxy configured)."""
        for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.delenv(var, raising=False)
        with patch("socket.getaddrinfo", side_effect=socket.gaierror("Name resolution failed")):
            assert is_safe_url("https://nonexistent.example.com") is False


class TestProxyEnvironmentDnsDelegation:
    """When an HTTP proxy is configured, DNS is delegated to the proxy.

    Sandbox / proxy-only environments (Docker + Squid, NVIDIA OpenShell,
    iron-proxy egress sandboxes) block direct DNS at the network level;
    only HTTP(S) via the proxy works. is_safe_url must not fail closed on
    the pre-flight DNS check there — the proxy is the egress boundary.
    Regression tests for #32217 / PR #68469.
    """

    @pytest.fixture(autouse=True)
    def _clear_proxy_env(self, monkeypatch):
        for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.delenv(var, raising=False)

    def test_dns_failure_allowed_when_proxy_configured(self, monkeypatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://host.docker.internal:9090")
        with patch("socket.getaddrinfo", side_effect=socket.gaierror("blocked at network level")):
            assert is_safe_url("https://api.openai.com/v1/models") is True

    def test_metadata_hostname_still_blocked_with_proxy(self, monkeypatch):
        """The blocked-hostname floor runs BEFORE the DNS skip."""
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:3128")
        with patch("socket.getaddrinfo", side_effect=socket.gaierror("no dns")):
            assert is_safe_url("http://metadata.google.internal/computeMetadata/v1/") is False

    def test_literal_metadata_ip_still_blocked_with_proxy(self, monkeypatch):
        """Literal IPs never take the DNS-failure path — floor intact."""
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:3128")
        assert is_safe_url("http://169.254.169.254/latest/meta-data/") is False


    def test_ipv6_scope_id_link_local_blocked(self):
        """fe80::1%eth0 — a scope-ID-bearing link-local address must not bypass
        the guard. ``ipaddress.ip_address`` rejects the ``%scope`` suffix, so
        the scope must be stripped before the block check rather than skipped.
        """
        with _resolves_to("fe80::1%eth0"):
            assert is_safe_url("http://[fe80::1%eth0]/") is False

    def test_unparseable_ip_after_scope_strip_fails_closed(self):
        """An address that is still unparseable after stripping the scope ID
        must fail closed (block), not be silently skipped."""
        with _resolves_to("not-an-ip%garbage"):
            assert is_safe_url("http://example.invalid/") is False

    def test_unexpected_error_fails_closed(self):
        """Unexpected exceptions should block, not allow."""
        with patch("utils.url_safety.urlparse", side_effect=ValueError("bad url")):
            assert is_safe_url("http://evil.com/") is False

    def test_benchmark_ip_blocked_for_non_allowlisted_host(self):
        with _resolves_to("198.18.0.23"):
            assert is_safe_url("https://example.com/file.jpg") is False

    @pytest.mark.parametrize("url, expected", [
        # the allowlisted host itself, over https
        ("https://multimedia.nt.qq.com.cn/download?id=123", True),
        # exception is an exact host match — subdomains stay blocked
        ("https://sub.multimedia.nt.qq.com.cn/download?id=123", False),
        # ... and requires https
        ("http://multimedia.nt.qq.com.cn/download?id=123", False),
    ])
    def test_qq_multimedia_hostname_exception(self, url, expected):
        with _resolves_to("198.18.0.23"):
            assert is_safe_url(url) is expected


class TestAsyncIsSafeUrl:
    """async_is_safe_url must match is_safe_url (runs DNS in a thread pool)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ip, url, expected", [
        ("93.184.216.34", "https://example.com/x", True),
        ("127.0.0.1", "http://localhost:8080/", False),
    ])
    async def test_matches_sync_verdict(self, ip, url, expected):
        with _resolves_to(ip):
            assert await async_is_safe_url(url) is expected


class TestSSRFGuardedHttpxClient:
    def test_connect_resolution_checks_private_ip_beyond_candidate_cap(self):
        answers = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (f"93.184.216.{idx}", 80))
            for idx in range(1, _MAX_SSRF_CONNECT_IPS + 1)
        ]
        answers.append(
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))
        )

        with patch("socket.getaddrinfo", return_value=answers):
            with pytest.raises(SSRFConnectionBlocked, match="metadata"):
                _resolved_http_connect_ips("example.com", 80, "http")


    @pytest.mark.asyncio
    async def test_async_backend_blocks_unix_socket_connects(self):
        import contextvars

        backend = _SSRFGuardedAsyncNetworkBackend(contextvars.ContextVar("test_schemes"))

        with pytest.raises(SSRFConnectionBlocked, match="Unix socket"):
            await backend.connect_unix_socket("/tmp/hermes.sock")

    def test_async_client_rejects_unpatchable_custom_transport(self):
        class CustomTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                return httpx.Response(200, request=request)

        with pytest.raises(SSRFConnectionBlocked, match="Unsupported async httpx transport"):
            create_ssrf_safe_async_client(transport=CustomTransport())

    @pytest.mark.asyncio
    async def test_async_client_preserves_env_proxy_mounts(self, monkeypatch):
        """Installing the guard must not disable or rewrite httpx env proxy setup."""
        for proxy_var in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "NO_PROXY",
            "no_proxy",
        ):
            monkeypatch.delenv(proxy_var, raising=False)
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:8080")

        client = create_ssrf_safe_async_client(timeout=0.01)
        try:
            proxy_transports = [
                transport
                for transport in client.__dict__.get("_mounts", {}).values()
                if transport is not None
            ]
            assert proxy_transports
            assert type(client._transport._pool._network_backend).__name__ == (
                "_SSRFGuardedAsyncNetworkBackend"
            )
            assert all(
                type(transport._pool._network_backend).__name__
                != "_SSRFGuardedAsyncNetworkBackend"
                for transport in proxy_transports
            )
        finally:
            await client.aclose()


class TestIsBlockedIp:
    """Direct tests for the _is_blocked_ip helper — one per blocked range.

    ``::ffff:`` forms cover the IPv4-mapped IPv6 bypass: Python's ipaddress
    module treats them as distinct from the plain IPv4 address, so membership
    checks miss them without explicit handling.
    """

    @pytest.mark.parametrize("ip_str", [
        "169.254.169.254",          # link-local / cloud metadata
        "0.0.0.0",                  # unspecified
        "224.0.0.1",                # multicast (not is_private)
        "100.64.0.1",               # CGNAT boundary (not is_private)
        "198.18.0.23",              # benchmark range
        "fd12::1",                  # IPv6 unique local
        "100::1",                   # discard-only
        "2001:2::1",                # IPv6 benchmarking
        "2001:20::1",               # ORCHIDv2
        "fec0::1",                  # deprecated site-local
        "::ffff:169.254.169.254",   # IPv4-mapped IPv6 metadata
    ])
    def test_blocked_ips(self, ip_str):
        ip = ipaddress.ip_address(ip_str)
        assert _is_blocked_ip(ip) is True, f"{ip_str} should be blocked"

    @pytest.mark.parametrize("ip_str", [
        "100.0.0.1",       # just below the CGNAT range
        "2606:4700::1",    # public IPv6
        "2001:30::1",      # just past ORCHIDv2 (2001:20::/28)
        "2001:4860:4860::8888",  # public IPv6 resolver
    ])
    def test_allowed_ips(self, ip_str):
        ip = ipaddress.ip_address(ip_str)
        assert _is_blocked_ip(ip) is False, f"{ip_str} should be allowed"


class TestGlobalAllowPrivateUrls:
    """Tests for the security.allow_private_urls config toggle."""

    @pytest.fixture(autouse=True)
    def _reset_cache(self):
        """Reset the module-level toggle cache before and after each test."""
        _reset_allow_private_cache()
        yield
        _reset_allow_private_cache()

    def test_default_is_false(self, monkeypatch):
        """Toggle defaults to False when no env var or config is set."""
        monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
        with patch("hermes_cli.config.read_raw_config", side_effect=Exception("no config")):
            assert _global_allow_private_urls() is False


    def test_config_security_string_false_stays_disabled(self, monkeypatch):
        """Quoted false must not opt out of SSRF protection."""
        monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
        cfg = {"security": {"allow_private_urls": "false"}}
        with patch("hermes_cli.config.read_raw_config", return_value=cfg):
            assert _global_allow_private_urls() is False


    @pytest.mark.parametrize("url", ["http://192.168.1.1/", "http://127.0.0.1:8080/admin"])
    def test_explicit_security_false_wins_over_browser_key(self, monkeypatch, url):
        """Enabling private URLs for the browser must not lift the global guard the operator set off."""
        monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
        cfg = {"security": {"allow_private_urls": False}, "browser": {"allow_private_urls": True}}
        with patch("hermes_cli.config.read_raw_config", return_value=cfg):
            assert _global_allow_private_urls() is False
            assert is_safe_url(url) is False

    def test_explicit_security_true_wins_over_browser_false(self, monkeypatch):
        monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
        cfg = {"security": {"allow_private_urls": True}, "browser": {"allow_private_urls": False}}
        with patch("hermes_cli.config.read_raw_config", return_value=cfg):
            assert _global_allow_private_urls() is True

    @pytest.mark.parametrize(
        "cfg",
        [
            {"browser": {"allow_private_urls": True}},
            {"security": {"allow_private_urls": ""}, "browser": {"allow_private_urls": True}},
            {"security": {"redact_secrets": True}, "browser": {"allow_private_urls": True}},
            {"security": {"allow_private_urls": None}, "browser": {"allow_private_urls": True}},
        ],
        ids=["no-security-section", "security-key-blank", "security-key-unset", "security-key-null"],
    )
    def test_browser_key_alone_does_not_lift_the_global_guard(self, monkeypatch, cfg):
        """browser.allow_private_urls is a browser-tool setting; config v68 moved the opt-outs that relied on it."""
        monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
        with patch("hermes_cli.config.read_raw_config", return_value={"_config_version": 68, **cfg}):
            assert _global_allow_private_urls() is False
            assert is_safe_url("http://192.168.1.1/") is False

    @pytest.mark.parametrize(
        "env, security, expected",
        [("true", False, True), ("1", None, True), ("false", True, False), ("0", True, False)],
    )
    def test_env_overrides_config(self, monkeypatch, env, security, expected):
        monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", env)
        cfg = {"security": {"allow_private_urls": security}, "browser": {"allow_private_urls": True}}
        with patch("hermes_cli.config.read_raw_config", return_value=cfg):
            assert _global_allow_private_urls() is expected

    @pytest.mark.parametrize(
        "profile_order",
        [("allowed", "blocked"), ("blocked", "allowed")],
        ids=["allowed-then-blocked", "blocked-then-allowed"],
    )
    def test_profile_scoped_config_does_not_reuse_another_profiles_opt_out(
        self, tmp_path, monkeypatch, profile_order
    ):
        """Multiplexed profiles must resolve their own private-URL policy."""
        from hermes_constants import (
            reset_hermes_home_override,
            set_hermes_home_override,
        )

        monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
        allowed_home = tmp_path / "allowed"
        blocked_home = tmp_path / "blocked"
        allowed_home.mkdir()
        blocked_home.mkdir()
        (allowed_home / "config.yaml").write_text(
            "security:\n  allow_private_urls: true\n", encoding="utf-8"
        )
        (blocked_home / "config.yaml").write_text(
            "security:\n  allow_private_urls: false\n", encoding="utf-8"
        )
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda *_args, **_kwargs: [(2, 1, 6, "", ("10.0.0.8", 0))],
        )

        def under_profile(home):
            token = set_hermes_home_override(home)
            try:
                return is_safe_url("http://profile-private.test/resource")
            finally:
                reset_hermes_home_override(token)

        homes = {"allowed": allowed_home, "blocked": blocked_home}
        expected = {"allowed": True, "blocked": False}
        for profile in profile_order:
            assert under_profile(homes[profile]) is expected[profile]


@pytest.mark.parametrize("process, own, allowed", [
    ("true", "false", False),
    (None, "true", True),
])
def test_served_profile_env_value_decides_its_own_checks(tmp_path, monkeypatch, process, own, allowed):
    """A served profile's ``.env`` is only in its secret scope, not in ``os.environ``."""
    from agent.runtime_scope import bind_state, scope_for_profile
    from agent.secret_scope import set_multiplex_active
    served = tmp_path / ".hermes" / "profiles" / "served"
    served.mkdir(parents=True)
    (served / ".env").write_text("" if own is None else f"HERMES_ALLOW_PRIVATE_URLS={own}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    if process:
        monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", process)
    set_multiplex_active(True)
    try:
        with bind_state(scope_for_profile(served), hydrate_secrets=False), _resolves_to("192.168.1.1"):
            assert is_safe_url("http://router.test/") is allowed
    finally:
        set_multiplex_active(False)


_GATEWAY_PROBE = """
import json, logging, os, sys
from pathlib import Path
root = Path(os.environ["HERMES_HOME"]); served = root / "profiles" / "served"
from hermes_cli.env_loader import load_hermes_dotenv
if sys.argv[1] != "no-load":
    load_hermes_dotenv(hermes_home=root)  # what every entry point runs first
from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import build_profile_secret_scope, set_multiplex_active, set_secret_scope
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_cli import private_urls_env
from utils import url_safety
if sys.argv[2] == "reload":  # the line is added to the launch .env while the process runs
    from hermes_cli.config import reload_env
    (root / ".env").write_text("HERMES_ALLOW_PRIVATE_URLS=" + sys.argv[3] + "\\n", encoding="utf-8")
    reload_env()
elif sys.argv[2] == "save":
    from hermes_cli.config import save_env_value
    save_env_value("HERMES_ALLOW_PRIVATE_URLS", sys.argv[3])
warnings = []
class _Keep(logging.Handler):
    def emit(self, record):
        if "HERMES_ALLOW_PRIVATE_URLS" in record.getMessage():
            warnings.append(record.getMessage())
private_urls_env.logger.addHandler(_Keep())
def ask(home):
    with bind_state(scope_for_profile(home)):
        return url_safety._global_allow_private_urls()
def ask_under_home_only(home):
    token = set_hermes_home_override(str(home))
    try:
        return url_safety._global_allow_private_urls()
    finally:
        reset_hermes_home_override(token)
out = {}
if sys.argv[1] == "scope-only":  # a binder that stamps the served home on the scope and sets no home override
    token = set_secret_scope(build_profile_secret_scope(served), profile_home=str(served))
    out["served"] = url_safety._global_allow_private_urls()
    token.reset()
    out["launch"] = url_safety._global_allow_private_urls()
elif sys.argv[1] in ("launch-scope", "stamped-launch-scope"):  # the launch profile's scope under a served home
    stamp = str(root) if sys.argv[1] == "stamped-launch-scope" else None
    token = set_secret_scope(build_profile_secret_scope(root), profile_home=stamp)
    out = {"launch": url_safety._global_allow_private_urls(), "served": ask_under_home_only(served),
           "again": ask_under_home_only(served)}
    token.reset()
elif sys.argv[1] == "home-only":  # a home override and no scope bound
    out = {"launch": url_safety._global_allow_private_urls(), "served": ask_under_home_only(served),
           "again": ask_under_home_only(served)}
else:
    set_multiplex_active(True)
    out = {"launch": ask(root), "served": ask(served), "again": ask(served)}
print(json.dumps({**out, "warnings": warnings}))
"""


# A Hermes process that loaded its .env and starts another one: prints the environment that one gets.
_STARTER_PROBE = """
import json, os, sys
from pathlib import Path
from hermes_cli.env_loader import load_hermes_dotenv
home = Path(os.environ["HERMES_HOME"])
load_hermes_dotenv(hermes_home=home)
from hermes_cli.gateway_restart_env import restart_watcher_env
from terminal_backends.local import gateway_child_env, host_gateway_child_env
env = {
    "host": host_gateway_child_env,
    "ensure": lambda: gateway_child_env(home, base=dict(os.environ)),
    "respawn": lambda: restart_watcher_env(["hermes", "gateway", "run"], host=False, home=None),
}[sys.argv[1]]()
print(json.dumps(env))
"""


def _run_probe(code, args, env):
    repo = str(Path(__file__).resolve().parents[2])
    done = subprocess.run([sys.executable, "-c", code, *args], env=env, cwd=repo,
                          capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def _gateway_answers(tmp_path, *, started=None, launch=None, own=None, config=None, managed=None,
                     launch_config=None, starter=None, starters=(), mode="multiplex", later=("none", "")):
    """Start a fresh process as a gateway would start: *started* in its environment, *launch* in the launch
    profile's ``.env``, *managed* in the managed ``.env``; the served profile has *own* in its ``.env`` and
    *config* in its ``config.yaml``. *later* is a (reload|save, value) change of the launch ``.env`` made
    while the process runs. *starters* are the Hermes processes, each started by the one before, that end in
    starting this one, and *starter* is the ``.env`` value of the named profile they run for (None: the
    launch profile itself)."""
    root = tmp_path / ".hermes"
    served = root / "profiles" / "served"
    served.mkdir(parents=True)
    line = "HERMES_ALLOW_PRIVATE_URLS={}\n".format
    (root / ".env").write_text(line(launch) if launch else "", encoding="utf-8")
    (root / "config.yaml").write_text(
        f"security:\n  allow_private_urls: {launch_config}\n" if launch_config else "{}\n", encoding="utf-8")
    (served / ".env").write_text(line(own) if own else "", encoding="utf-8")
    (served / "config.yaml").write_text(
        f"security:\n  allow_private_urls: {config}\n" if config else "{}\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "HERMES_ALLOW_PRIVATE_URLS"}
    (tmp_path / "managed").mkdir()
    (tmp_path / "managed" / ".env").write_text(line(managed) if managed else "", encoding="utf-8")
    env.update(HERMES_HOME=str(root), HOME=str(tmp_path), HERMES_MANAGED_DIR=str(tmp_path / "managed"))
    if started:
        env["HERMES_ALLOW_PRIVATE_URLS"] = started
    if starter:
        named = root / "profiles" / "starter"
        named.mkdir()
        (named / ".env").write_text(line(starter), encoding="utf-8")
        env["HERMES_HOME"] = str(named)
    for name in starters:
        env = _run_probe(_STARTER_PROBE, [name], env)
    return _run_probe(_GATEWAY_PROBE, [mode, *later], env), served


@pytest.mark.parametrize("given, launch_allowed, served_allowed", [
    ({"launch": "true"}, True, False),                       # the launch .env line is that profile's only
    ({"launch": "false", "config": "true"}, False, True),
    ({"started": "true"}, True, True),                       # systemd / Docker / shell: every profile
    ({"started": "true", "launch": "true"}, True, True),
    ({"started": "false", "config": "true"}, False, False),
    ({"launch": "true", "own": "true"}, True, True),
    ({"launch": "true", "config": "true"}, True, True),
    ({"started": "true", "own": "false"}, True, False),
    ({"started": "false", "launch": "true"}, True, False),
    ({"started": "true", "launch": "false"}, False, True),
    # the line reaches the process later, through a reload or a save
    ({"later": ("reload", "true")}, True, False),
    ({"later": ("save", "true")}, True, False),
    ({"later": ("reload", "false"), "config": "true"}, False, True),
    ({"started": "true", "later": ("save", "true")}, True, True),
    ({"started": "false", "later": ("save", "true"), "config": "true"}, True, False),
    # a home override with no scope bound reads that home's own values too
    ({"launch": "true", "mode": "home-only"}, True, False),
    ({"launch": "true", "own": "true", "mode": "home-only"}, True, True),
    ({"started": "true", "own": "false", "mode": "home-only"}, True, False),
    ({"managed": "false", "config": "true", "mode": "home-only"}, False, False),
    ({"managed": "true", "mode": "home-only"}, True, True),
    ({"managed": "false", "config": "true"}, False, False),
    ({"started": "true", "mode": "no-load"}, True, True),    # no dotenv load ran: the process value is a start value
    # started by a Hermes process that has the .env loaded: its line is still no start value, a real one stays one
    ({"launch": "true", "starters": ["host"]}, True, False),
    ({"launch": "true", "starters": ["ensure"]}, True, False),
    ({"launch": "true", "starters": ["respawn"]}, True, False),
    ({"launch": "true", "starters": ["ensure", "respawn", "host", "host"]}, True, False),
    ({"started": "true", "launch": "false", "starters": ["host", "respawn"]}, False, True),
    ({"started": "false", "launch": "true", "config": "true", "starters": ["host"]}, True, False),
    # a named profile's process starts the default gateway: neither profile's line is a start value
    ({"starter": "true", "starters": ["host"]}, False, False),
    ({"starter": "false", "launch": "true", "starters": ["host"]}, True, False),
    ({"started": "false", "starter": "true", "launch": "true", "config": "true", "starters": ["host"]}, True, False),
    # the launch profile's scope is bound while the home names the served one: the served profile's values decide
    ({"launch": "true", "mode": "launch-scope"}, True, False),
    ({"launch": "true", "mode": "stamped-launch-scope"}, True, False),
    ({"launch": "false", "own": "true", "mode": "launch-scope"}, False, True),
])
def test_launch_env_file_value_counts_for_the_launch_profile_only(tmp_path, given, launch_allowed, served_allowed):
    answers, _ = _gateway_answers(tmp_path, **given)
    assert (answers["launch"], answers["served"], answers["again"]) == (launch_allowed, served_allowed, served_allowed)


@pytest.mark.parametrize("given", [
    {"launch": "true"}, {"later": ("reload", "true")}, {"launch": "true", "mode": "home-only"},
    {"launch": "true", "starters": ["host"]},
])
def test_served_profile_is_told_once_which_setting_to_add(tmp_path, given):
    answers, served = _gateway_answers(tmp_path, **given)
    assert len(answers["warnings"]) == 1
    assert str(served) in answers["warnings"][0] and "security.allow_private_urls: true" in answers["warnings"][0]


@pytest.mark.parametrize("given", [
    {"started": "true"}, {"launch": "true", "own": "true"}, {"launch": "true", "config": "true"},
    {"launch": "false"}, {}, {"launch": "true", "own": "true", "mode": "home-only"},
])
def test_no_warning_when_nothing_was_dropped(tmp_path, given):
    assert _gateway_answers(tmp_path, **given)[0]["warnings"] == []


def test_served_scope_without_home_override_does_not_decide_for_the_launch_profile(tmp_path):
    answers, _ = _gateway_answers(tmp_path, own="true", mode="scope-only")
    assert (answers["served"], answers["launch"]) == (True, False)


@pytest.mark.parametrize("configs, served_allowed", [({"launch_config": "true"}, False), ({"config": "true"}, True)])
def test_served_scope_without_home_override_reads_the_served_config(tmp_path, configs, served_allowed):
    assert _gateway_answers(tmp_path, mode="scope-only", **configs)[0]["served"] is served_allowed


class TestAllowPrivateUrlsIntegration:
    """Integration tests: is_safe_url respects the global toggle."""

    @pytest.fixture(autouse=True)
    def _reset_cache(self):
        _reset_allow_private_cache()
        yield
        _reset_allow_private_cache()

    @pytest.mark.parametrize("ip, url", [
        ("192.168.1.1", "http://router.local"),
        # 198.18.x.x (benchmark / OpenWrt proxy range) must pass too
        ("198.18.23.183", "https://nousresearch.com"),
    ])
    def test_private_ip_allowed_when_toggle_on(self, monkeypatch, ip, url):
        monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
        with _resolves_to(ip):
            assert is_safe_url(url) is True

    # --- Cloud metadata always blocked regardless of toggle ---

    @pytest.mark.parametrize("ip, url", [
        ("fd00:ec2::254", "http://[fd00:ec2::254]/latest/"),          # AWS IPv6 IMDS
        ("100.100.100.200", "http://100.100.100.200/latest/meta-data/"),  # Alibaba
    ])
    def test_metadata_ip_blocked_even_with_toggle(self, monkeypatch, ip, url):
        monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
        with _resolves_to(ip):
            assert is_safe_url(url) is False

    def test_metadata_hostname_blocked_even_with_toggle(self, monkeypatch):
        """metadata.google.internal is ALWAYS blocked."""
        monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
        assert is_safe_url("http://metadata.google.internal/computeMetadata/v1/") is False

    def test_dns_failure_still_blocked_with_toggle(self, monkeypatch):
        """DNS failures are still blocked even with toggle on."""
        monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
        for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.delenv(var, raising=False)
        with patch("socket.getaddrinfo", side_effect=socket.gaierror("fail")):
            assert is_safe_url("https://nonexistent.example.com") is False


class TestIsAlwaysBlockedUrl:
    """The always-blocked floor — cloud metadata only, narrower than is_safe_url."""

    # -- The sentinel set that must always block --------------------------------

    @pytest.mark.parametrize("url", [
        "http://169.254.42.1/",                      # any /16 link-local (incl. IMDS)
        "http://100.100.100.200/latest/meta-data/",   # Alibaba Cloud
    ])
    def test_literal_imds_ips_always_blocked(self, url):
        assert is_always_blocked_url(url) is True

    def test_gcp_metadata_hostname_always_blocked_even_without_dns(self):
        """metadata.google.internal blocks by hostname, no DNS needed."""
        with patch("socket.getaddrinfo", side_effect=socket.gaierror("nope")):
            assert is_always_blocked_url("http://metadata.google.internal/") is True

    def test_scope_id_imds_in_floor_blocked(self):
        """An attacker-controlled hostname resolving to a scope-ID-bearing,
        IPv4-mapped IMDS address must be caught after the scope is stripped,
        not skipped as unparseable."""
        with _resolves_to("::ffff:169.254.169.254%eth0"):
            assert is_always_blocked_url("http://attacker-controlled.example.com/") is True

    # -- Things the floor must NOT block ----------------------------------------

    def test_public_url_not_blocked(self):
        assert is_always_blocked_url("https://example.com/path") is False

    def test_ordinary_private_urls_not_in_floor(self):
        """Floor is narrower than is_safe_url — ordinary private URLs pass.

        CGNAT is blocked by is_safe_url but must not be claimed by the floor.
        """
        assert is_always_blocked_url("http://127.0.0.1:8080/") is False
        assert is_always_blocked_url("http://100.64.0.1/") is False

    def test_dns_failure_not_in_floor(self):
        """DNS failure on a non-sentinel hostname = not always-blocked.

        Caller's ordinary fail-closed path (is_safe_url) handles that case.
        """
        with patch("socket.getaddrinfo", side_effect=socket.gaierror("fail")):
            assert is_always_blocked_url("http://nonexistent.example.com/") is False

    def test_malformed_url_not_in_floor(self):
        """Parse errors don't claim always-blocked status."""
        assert is_always_blocked_url("not a url at all") is False

    def test_floor_ignores_allow_private_urls_toggle(self, monkeypatch):
        """security.allow_private_urls can NOT unblock cloud metadata."""
        monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
        assert is_always_blocked_url("http://169.254.169.254/") is True


class TestIPv4MappedIPv6SSRF:
    """Regression tests for SSRF bypass via IPv4-mapped IPv6 addresses.

    DNS resolvers may return ``::ffff:x.x.x.x`` for IPv4-only hosts, which
    Python's ipaddress module treats as distinct from the plain IPv4 address.
    """

    @pytest.mark.parametrize("ip, url", [
        ("::ffff:169.254.169.254", "http://aws-metadata.internal/"),
        # in the CGNAT range, so a different block branch than link-local
        ("::ffff:100.100.100.200", "http://aliyun-metadata.internal/"),
    ])
    def test_ipv4_mapped_metadata_blocked(self, ip, url):
        with _resolves_to(ip):
            assert is_safe_url(url) is False


class TestIPv4TranslatedIPv6SSRF:
    """IPv4 answers can arrive wrapped as ``::ffff:0:x.x.x.x`` (RFC 2765 IPv4-translated — on the
    reporting macOS host, fake-IP TUN DNS returns it alongside the plain address).
    ``IPv6Address.ipv4_mapped`` is None for that form, so declaration coverage, the connect-time
    check and the metadata floor must all classify it by the IPv4 it wraps."""

    @pytest.fixture
    def declared(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.read_raw_config",
            lambda: {"security": {"fake_ip_ranges": ["198.18.0.0/15"]}},
        )
        _reset_allow_private_cache()
        yield
        _reset_allow_private_cache()

    def test_declared_sentinel_block_covers_the_translated_wrapper(self, declared):
        # ::ffff:0:c612:58 wraps 198.18.0.88 — inside the declared block.
        with _resolves_to("::ffff:0:c612:58"):
            assert is_safe_url("https://example.com/") is True
        with _resolves_to("::ffff:0:c612:58"):
            assert _resolved_http_connect_ips("example.com", 443, "https") == ["::ffff:0:c612:58"]

    def test_translated_metadata_wrapper_still_hits_the_floor(self, monkeypatch):
        # ::ffff:0:a9fe:a9fe wraps 169.254.169.254; the floor ignores allow_private_urls.
        _reset_allow_private_cache()
        with _resolves_to("::ffff:0:a9fe:a9fe"):
            assert is_always_blocked_url("http://evil.example/") is True
        monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
        _reset_allow_private_cache()
        with _resolves_to("::ffff:0:a9fe:a9fe"):
            assert is_safe_url("http://evil.example/") is False
        _reset_allow_private_cache()

    def test_literal_translated_wrapper_hits_the_floor_without_dns(self):
        # Attacker input need not come through DNS: the URL can carry the wrapper itself.
        with patch("socket.getaddrinfo", side_effect=socket.gaierror("nope")):
            assert is_always_blocked_url("http://[::ffff:0:a9fe:a9fe]/") is True


class TestNAT64WellKnownPrefixSSRF:
    """DNS64 resolvers synthesize ``64:ff9b::x.x.x.x`` (RFC 6052 well-known prefix) for A-only
    hostnames on NAT64 networks (carrier mobile data, dual-stack-lite consumer ISPs). CPython
    flags the whole prefix ``is_reserved``, so every public site behind it was a false-positive
    SSRF block; the embedded IPv4 must decide — on the pre-flight check, the metadata floor
    (also with ``allow_private_urls`` on) and the connect-time transport check alike."""

    @pytest.mark.parametrize("ip_str, embedded", [
        ("64:ff9b::a9fe:a9fe", "169.254.169.254"),  # cloud metadata
        ("64:ff9b::0a00:0001", "10.0.0.1"),          # RFC 1918
        ("64:ff9b::7f00:0001", "127.0.0.1"),         # loopback
        ("64:ff9b::c0a8:0001", "192.168.0.1"),       # RFC 1918
        ("64:ff9b::6440:0001", "100.64.0.1"),        # CGNAT
        ("64:ff9b::e000:0001", "224.0.0.1"),         # multicast
        ("64:ff9b::", "0.0.0.0"),                    # unspecified
    ])
    def test_embedded_blocked_ranges_stay_blocked(self, ip_str, embedded):
        ip = ipaddress.ip_address(ip_str)
        assert _is_blocked_ip(ip) is True, f"{ip_str} (wraps {embedded}) must stay blocked"

    def test_embedded_public_ipv4_is_allowed(self):
        # 64:ff9b::808:808 wraps 8.8.8.8 — a public service reachable via NAT64.
        assert _is_blocked_ip(ipaddress.ip_address("64:ff9b::808:808")) is False

    def test_public_nat64_answer_passes_preflight(self):
        with _resolves_to("64:ff9b::d896:141"):  # wraps 216.150.1.65
            assert is_safe_url("https://example.com/") is True

    def test_nat64_metadata_answer_hits_the_floor(self):
        with _resolves_to("64:ff9b::a9fe:a9fe"):
            assert is_always_blocked_url("http://imds.example/") is True

    def test_nat64_metadata_stays_blocked_with_allow_private_urls(self, monkeypatch):
        # The toggle skips _is_blocked_ip(); the floor must still unwrap NAT64.
        monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
        _reset_allow_private_cache()
        try:
            with _resolves_to("64:ff9b::a9fe:a9fe"):
                assert is_safe_url("http://imds.example/") is False
        finally:
            _reset_allow_private_cache()

    def test_literal_nat64_metadata_wrapper_hits_the_floor_without_dns(self):
        # URL input need not come through DNS: the wrapper can be in the URL itself.
        with patch("socket.getaddrinfo", side_effect=socket.gaierror("nope")):
            assert is_always_blocked_url("http://[64:ff9b::a9fe:a9fe]/") is True

    def test_connect_path_allows_public_nat64(self):
        with _resolves_to("64:ff9b::d896:141"):
            assert (
                _resolved_http_connect_ips("example.com", 443, "https")
                == ["64:ff9b::d896:141"]
            )

    def test_connect_path_blocks_nat64_metadata(self):
        with _resolves_to("64:ff9b::a9fe:a9fe"):
            with pytest.raises(SSRFConnectionBlocked, match="metadata"):
                _resolved_http_connect_ips("example.com", 443, "https")


# 169.254.169.254 (a9fe:a9fe) as each IPv6 form that delivers to an embedded IPv4 address.
_EMBEDDED_METADATA_FORMS = [
    pytest.param("64:ff9b::a9fe:a9fe", id="nat64-well-known"),
    pytest.param("64:ff9b:1::a9fe:a9fe", id="nat64-local-use-96"),
    pytest.param("64:ff9b:1:a9fe:a9:fe00::", id="nat64-local-use-48"),
    pytest.param("64:ff9b:1:a9:fe:a9fe::", id="nat64-local-use-56"),
    pytest.param("64:ff9b:1:0:a9:fea9:fe00:0", id="nat64-local-use-64"),
    pytest.param("2002:a9fe:a9fe::1", id="6to4"),
    pytest.param("::a9fe:a9fe", id="ipv4-compatible"),
    pytest.param("2001:0:4136:e378:8000:63bf:5601:5601", id="teredo-client"),
    pytest.param("2001:0:a9fe:a9fe:0:0:f7f7:f7f7", id="teredo-server"),
]


class TestEmbeddedIPv4MetadataFloor:
    """The metadata floor holds with ``allow_private_urls`` on for every IPv6 form that carries
    a metadata IPv4 address — as a URL literal, a DNS answer, and at connect time — while the
    toggle keeps allowing ordinary addresses in the same forms."""

    @pytest.fixture(autouse=True)
    def _allow_private(self, monkeypatch):
        monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
        _reset_allow_private_cache()
        yield
        _reset_allow_private_cache()

    @pytest.mark.parametrize("ip_str", _EMBEDDED_METADATA_FORMS)
    def test_literal_form_is_blocked(self, ip_str):
        url = f"http://[{ip_str}]/latest/meta-data/"
        assert is_safe_url(url) is False
        assert is_always_blocked_url(url) is True

    @pytest.mark.parametrize("ip_str", _EMBEDDED_METADATA_FORMS)
    def test_dns_answer_is_blocked_before_and_at_connect(self, ip_str):
        with _resolves_to(ip_str):
            assert is_safe_url("http://imds.example/") is False
            with pytest.raises(SSRFConnectionBlocked, match="metadata"):
                _resolved_http_connect_ips("imds.example", 80, "http")

    @pytest.mark.parametrize("ip_str", [
        "64:ff9b:1::a00:1",      # local-use NAT64 of 10.0.0.1
        "2002:a00:1::1",         # 6to4 of 10.0.0.1
        "2002:808:808::1",       # 6to4 of 8.8.8.8
        "::a00:1",               # IPv4-compatible 10.0.0.1
        "2001:0:808:808:0:0:f7f7:f7f7",  # Teredo, server and client 8.8.8.8
    ])
    def test_toggle_still_allows_non_metadata_embeddings(self, ip_str):
        assert is_safe_url(f"http://[{ip_str}]/") is True


@pytest.mark.parametrize("ip_str", _EMBEDDED_METADATA_FORMS)
def test_embedded_metadata_forms_blocked_without_the_toggle(ip_str, monkeypatch):
    monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "false")
    _reset_allow_private_cache()
    try:
        assert is_safe_url(f"http://[{ip_str}]/") is False
    finally:
        _reset_allow_private_cache()


class _FakeResponse:
    """Minimal stand-in for an httpx response as seen inside a response hook."""

    def __init__(self, *, is_redirect, location=None, url="", next_request=None):
        self.is_redirect = is_redirect
        self.headers = {"location": location} if location else {}
        self.url = url
        self.next_request = next_request


class _FakeNextRequest:
    def __init__(self, url):
        self.url = url


class TestRedirectTargetFromResponse:
    """redirect_target_from_response is the SSRF-guard boundary for httpx hooks.

    Inside httpx AsyncClient response hooks, ``response.next_request`` is often
    ``None`` even for a real redirect, so a guard keyed only on it silently
    never fires. Resolving from the ``Location`` header closes that hole.
    """

    def test_absolute_location_without_next_request(self):
        # The exact bypass: redirect present, next_request unset, private target.
        resp = _FakeResponse(
            is_redirect=True,
            location="http://169.254.169.254/latest/meta-data",
            url="https://public.example/image.png",
        )
        assert (
            redirect_target_from_response(resp)
            == "http://169.254.169.254/latest/meta-data"
        )


    def test_falls_back_to_next_request_when_no_location(self):
        resp = _FakeResponse(
            is_redirect=True,
            next_request=_FakeNextRequest("http://10.0.0.1/meta"),
        )
        assert redirect_target_from_response(resp) == "http://10.0.0.1/meta"


class TestDeclaredFakeIpSentinelRanges:
    """A local TUN proxy answers DNS with a fake-ip block — declared in ``security.fake_ip_ranges``.

    On such a host every name outside the proxy's filter resolves into that block, so keying the
    guard on the resolver's answer blocked every outbound fetch (web_extract, platform attachment
    downloads, the browser relay) while the request never reached the network at all. The exemption
    is per-host opt-in and scoped to the declared block — an undeclared host keeps the ordinary
    private-address verdict (see TestProxyEnvironmentDnsDelegation).
    """

    @pytest.fixture
    def declared(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.read_raw_config",
            lambda: {"security": {"fake_ip_ranges": ["198.18.0.0/15"]}},
        )
        _reset_allow_private_cache()
        yield
        _reset_allow_private_cache()

    def test_declared_sentinel_is_dialable_pre_flight_and_at_connect_time(self, declared):
        with _resolves_to("198.18.1.125"):
            assert is_safe_url("https://example.com/") is True
        with _resolves_to("198.18.0.55"):
            assert _resolved_http_connect_ips("example.com", 443, "https") == ["198.18.0.55"]

    def test_declaration_excuses_only_the_declared_block(self, declared):
        # Real private answers and the cloud-metadata floor stay blocked under the declaration...
        with _resolves_to("192.168.99.99"):
            assert is_safe_url("https://example.com/") is False
        with _resolves_to("169.254.169.254"):
            assert is_safe_url("http://example.com/") is False
        # ...and the sentinel block itself is blocked again once the declaration is gone.
        _reset_allow_private_cache()
        with patch("hermes_cli.config.read_raw_config", dict), _resolves_to("198.18.0.23"):
            assert is_safe_url("https://example.com/file.jpg") is False

    @pytest.mark.parametrize(
        ("declared", "ip", "allowed"),
        [
            # An IPv6 declaration keeps naming the NAT64 address itself...
            (["64:ff9b::c612:0/112"], "64:ff9b::c612:1", True),
            # ...and an IPv4 declaration matches the IPv4 the NAT64 address carries.
            (["198.18.0.0/15"], "64:ff9b::c612:1", True),
            # A declaration over the whole NAT64 prefix does not excuse an embedded RFC 1918 address.
            (["64:ff9b::/96"], "64:ff9b::a00:5", False),
        ],
    )
    def test_declaration_matches_nat64_answers(self, monkeypatch, declared, ip, allowed):
        monkeypatch.setattr("hermes_cli.config.read_raw_config", lambda: {"security": {"fake_ip_ranges": declared}})
        _reset_allow_private_cache()
        try:
            with _resolves_to(ip):
                assert is_safe_url("https://example.com/") is allowed
                if allowed:
                    assert _resolved_http_connect_ips("example.com", 443, "https") == [ip]
                else:
                    with pytest.raises(SSRFConnectionBlocked):
                        _resolved_http_connect_ips("example.com", 443, "https")
        finally:
            _reset_allow_private_cache()

    @pytest.mark.parametrize(
        ("declared", "ip"),
        [
            (["10.0.0.0/8"], "10.0.0.5"),  # RFC 1918
            (["127.0.0.0/8"], "127.0.0.1"),  # loopback
            (["100.64.0.0/10"], "100.64.0.1"),  # CGNAT
            (["fc00::/7"], "fd00::1"),  # ULA
            (["0.0.0.0/0"], "192.168.1.1"),  # catch-all overlaps the unspecified address
            (["::/0"], "::1"),  # v6 catch-all overlaps the unspecified address
        ],
    )
    def test_declaration_cannot_excuse_reserved_classes(self, monkeypatch, declared, ip):
        # A declared block is trusted like allow_private_urls, so it must not be able to name
        # loopback/RFC 1918/CGNAT/ULA/unspecified space — those classes stay blocked no matter
        # what the config says; the overlapping entry is dropped, it does not widen the guard.
        monkeypatch.setattr(
            "hermes_cli.config.read_raw_config",
            lambda: {"security": {"fake_ip_ranges": declared + ["198.18.0.0/15"]}},
        )
        _reset_allow_private_cache()
        try:
            with _resolves_to(ip):
                assert is_safe_url("https://example.com/") is False
            with _resolves_to("198.18.1.125"):  # the legitimate sibling declaration still works
                assert is_safe_url("https://example.com/") is True
        finally:
            _reset_allow_private_cache()


class TestDefaultUserAgent:
    """CDNs with basic bot detection (upload.wikimedia.org) 403 httpx's bare
    ``python-httpx/x`` UA, so every SSRF-safe client identifies itself by default."""

    def test_requests_carry_identifying_user_agent_by_default(self):
        seen = []
        transport = httpx.MockTransport(lambda req: seen.append(req.headers.get_list("user-agent")) or httpx.Response(200))
        client = create_ssrf_safe_client(timeout=1)
        client._transport = transport
        try:
            client.get("http://example.invalid/x.jpg")
        finally:
            client.close()
        assert seen == [[DEFAULT_USER_AGENT]]

    @pytest.mark.asyncio
    async def test_caller_user_agent_wins_and_caller_headers_are_not_mutated(self):
        caller = {"user-agent": "custom-agent/1.0"}
        client = create_ssrf_safe_async_client(timeout=1, headers=caller)
        try:
            assert client.headers.get_list("user-agent") == ["custom-agent/1.0"]
        finally:
            await client.aclose()
        assert caller == {"user-agent": "custom-agent/1.0"}


@pytest.mark.parametrize("host, metadata", [
    ("169.254.169.254", True), ("169.254.170.2", True), ("100.100.100.200", True), ("fd00:ec2::254", True),
    ("::ffff:169.254.169.254", True), ("64:ff9b::a9fe:a9fe", True), ("2002:a9fe:a9fe::1", True), ("Metadata.Google.Internal.", True),
    # Other spellings of the same hosts, which a proxy may accept.
    ("169.254.43518", True), ("169.254.169%2e254", True), ("%31%36%39.254.169.254", True), ("0xa9fea9fe", True),
    ("2852039166", True), ("metadata%2egoogle.internal", True), ("169.254.169%E3%80%82254", True),
    ("fd00:ec2::254%25eth0", True),
    ("169.254.258", False), ("169.254.1%2e2", False), ("192.168.276", False), ("fe80::1%25eth0", False),
    ("api%2eexample.com", False), ("a%00b", False),
    # Podman's host.containers.internal, a direct link between two machines, LAN, loopback, Tailscale.
    ("169.254.1.2", False), ("fe80::1", False), ("192.168.1.20", False), ("127.0.0.1", False),
    ("100.100.1.2", False), ("api.example.com", False), ("", False),
])
def test_is_cloud_metadata_host_names_only_metadata_services(host, metadata):
    from utils.url_safety import is_cloud_metadata_host

    assert is_cloud_metadata_host(host) is metadata


@pytest.fixture
def internal_server():
    """A loopback HTTP server standing in for an internal service (it answers proxied requests too)."""
    import http.server
    import threading
    hits = []

    class _Internal(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "6")
            self.end_headers()
            self.wfile.write(b"secret")

        def log_message(self, *_a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Internal)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], hits
    server.shutdown()
    server.server_close()


async def _aiohttp_download(url, session_kwargs, **get_kwargs):
    from utils.url_safety import create_ssrf_safe_aiohttp_session
    async with create_ssrf_safe_aiohttp_session(**session_kwargs) as session:
        async with session.get(url, allow_redirects=False, **get_kwargs) as resp:
            return await resp.read()


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["rebind.example", "127.0.0.1"])
async def test_aiohttp_dial_to_an_internal_address_is_refused(internal_server, monkeypatch, host):
    """A name that turned internal after ``is_safe_url``, and a literal IP, which aiohttp never resolves."""
    port, hits = internal_server
    monkeypatch.setattr(socket, "getaddrinfo", lambda _h, p, *_a, **_k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", p))])
    # The proxy's own hostname is no exemption when the target is dialed directly.
    monkeypatch.setenv("HTTP_PROXY", f"http://{host}:1")
    monkeypatch.setenv("NO_PROXY", host)
    with pytest.raises(SSRFConnectionBlocked, match="during connect"):
        await _aiohttp_download(f"http://{host}:{port}/x", {"trust_env": True})
    assert hits == []


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["proxy", "session-proxy", "allow_private_urls"])
async def test_aiohttp_dial_keeps_local_routes_the_user_set_up(internal_server, monkeypatch, route):
    port, hits = internal_server
    origin = f"http://127.0.0.1:{port}"
    if route == "proxy":
        body = await _aiohttp_download("http://files.example/x", {}, proxy=origin)
    elif route == "session-proxy":
        body = await _aiohttp_download("http://files.example/x", {"proxy": origin})
    else:
        monkeypatch.setattr("utils.url_safety._global_allow_private_urls", lambda: True)
        body = await _aiohttp_download(f"{origin}/x", {})
    assert body == b"secret" and len(hits) == 1


@pytest.mark.asyncio
async def test_aiohttp_session_refuses_a_connector_that_would_skip_the_check():
    import aiohttp
    from utils.url_safety import create_ssrf_safe_aiohttp_session
    async with aiohttp.TCPConnector() as plain:
        with pytest.raises(ValueError, match="unchecked"):
            create_ssrf_safe_aiohttp_session(connector=plain)
