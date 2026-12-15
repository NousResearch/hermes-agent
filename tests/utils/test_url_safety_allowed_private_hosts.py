"""``security.allowed_private_hosts`` pins names to the only servers they may resolve to.

A pinned name is dialable at its servers without ``allow_private_urls``; any other answer, private
or public, is refused (pre-flight and at TCP connect) and logged as possible DNS spoofing, even with
``allow_private_urls`` on. The pin opens the name, never the address: a bare-IP URL or an unpinned
name stays under the ordinary verdict. Each test reads a real ``config.yaml`` in a temporary profile
home; only DNS is mocked.
"""

import logging
import socket
from pathlib import Path
from unittest.mock import patch

import pytest

from hermes_cli import managed_scope
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from utils.url_safety import (
    SSRFConnectionBlocked,
    _reset_allow_private_cache,
    _resolved_http_connect_ips,
    is_safe_url,
)

SERVER = "192.168.50.20"
OTHER = "192.168.50.1"
HOST = "skills.home.example"


def _resolves_to(*ips):
    family = {True: socket.AF_INET6, False: socket.AF_INET}
    return patch("socket.getaddrinfo", return_value=[
        (family[":" in ip], socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ips])


def _reset() -> None:
    managed_scope.invalidate_managed_cache()
    _reset_allow_private_cache()


@pytest.fixture
def managed_dir(tmp_path, monkeypatch):
    """An empty managed scope (no host /etc/hermes leaks in) the test may write to."""
    md = tmp_path / "managed"
    md.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(md))
    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    _reset()
    yield md
    _reset()


@pytest.fixture
def profile(tmp_path, managed_dir):
    """Bind a profile home whose config.yaml is *body*; unbound again at teardown."""
    tokens = []

    def bind(body: str, name: str = "home") -> Path:
        home = tmp_path / name
        home.mkdir(exist_ok=True)
        (home / "config.yaml").write_text(body, encoding="utf-8")
        tokens.append(set_hermes_home_override(home))
        _reset()
        return home

    yield bind
    for token in reversed(tokens):
        reset_hermes_home_override(token)


def _pins(pins: dict, extra: str = "") -> str:
    body = "security:\n" + extra + "  allowed_private_hosts:\n"
    for server, names in pins.items():
        body += f"    - server: '{server}'\n      names:\n" + "".join(f"        - '{n}'\n" for n in names)
    return body


def _verdicts(*ips: str, host: str = HOST) -> tuple[bool, bool]:
    """(pre-flight verdict, connect-time verdict) for *host* resolving to *ips*."""
    with _resolves_to(*ips):
        preflight = is_safe_url(f"https://{host}/index.json")
        try:
            _resolved_http_connect_ips(host, 443, "https")
        except SSRFConnectionBlocked:
            return preflight, False
    return preflight, True


def test_pinned_name_reaches_its_server_and_nothing_else(profile, caplog):
    profile(_pins({SERVER: [HOST]}))
    assert _verdicts(SERVER) == (True, True)
    with caplog.at_level(logging.WARNING, logger="utils.url_safety"):
        assert _verdicts(OTHER) == (False, False)
        assert _verdicts("93.184.216.34") == (False, False)  # a public answer is just as wrong
        assert _verdicts(SERVER, OTHER) == (False, False)  # every answer must be the server
    assert "Possible DNS spoofing" in caplog.text and HOST in caplog.text


def test_pin_still_binds_with_allow_private_urls_on(profile):
    profile(_pins({SERVER: [HOST]}, extra="  allow_private_urls: true\n"))
    assert _verdicts(OTHER) == (False, False)
    assert _verdicts(SERVER) == (True, True)
    assert _verdicts(OTHER, host="nas.home.example") == (True, True)  # unpinned names: as before


def test_pin_opens_the_name_not_the_address(profile):
    profile(_pins({SERVER: [HOST]}))
    assert _verdicts(SERVER, host="other.home.example") == (False, False)
    assert is_safe_url(f"http://{SERVER}/") is False


def test_wildcard_covers_names_under_the_suffix_only(profile):
    profile(_pins({SERVER: ["*.home.example"]}))
    assert _verdicts(SERVER, host="wiki.home.example") == (True, True)
    assert _verdicts(SERVER, host="a.b.home.example") == (True, True)
    assert _verdicts(OTHER, host="wiki.home.example") == (False, False)
    assert _verdicts(SERVER, host="home.example") == (False, False)  # the suffix itself is not pinned
    assert _verdicts(SERVER, host="evilhome.example") == (False, False)


def test_several_servers_each_keep_their_own_names(profile):
    laptop = "10.0.0.12"
    profile(_pins({SERVER: [HOST, "both.home.example"], laptop: ["laptop.home.example", "both.home.example"]}))
    assert _verdicts(laptop, host="laptop.home.example") == (True, True)
    assert _verdicts(SERVER, host="laptop.home.example") == (False, False)
    assert _verdicts(laptop, host=HOST) == (False, False)
    assert _verdicts(SERVER, laptop, host="both.home.example") == (True, True)


def test_ipv4_mapped_answer_matches_its_server(profile):
    profile(_pins({SERVER: [HOST]}))
    assert _verdicts(f"::ffff:{SERVER}") == (True, True)


@pytest.mark.parametrize("server", [
    "127.0.0.1", "169.254.169.254", "169.254.10.10", "0.0.0.0", "::1", "fe80::1", "::ffff:127.0.0.1",
    "64:ff9b:1::7f00:1",                       # local-use NAT64 carrying 127.0.0.1
    "2002:7f00:1::1",                          # 6to4 carrying 127.0.0.1
    "2001:0:4136:e378:8000:63bf:80ff:fffe",    # Teredo
    "::7f00:1",                                # IPv4-compatible 127.0.0.1
])
def test_unpinnable_servers_are_dropped(profile, server):
    profile(_pins({server: [HOST]}))
    assert _verdicts(server) == (False, False)


@pytest.mark.parametrize("server", ["192.168.50.0/24", "not-an-ip"])
def test_server_must_be_one_address(profile, server):
    profile(_pins({server: [HOST]}))
    assert _verdicts(SERVER) == (False, False)


@pytest.mark.parametrize("name", ["192.168.50.20", "*", "*.", "bad name", "a..b"])
def test_invalid_names_are_dropped(profile, name):
    profile(_pins({SERVER: [name]}))
    assert is_safe_url(f"http://{SERVER}/") is False


def test_managed_false_pin_ignores_profile_pins(profile, managed_dir):
    (managed_dir / "config.yaml").write_text("security:\n  allow_private_urls: false\n", encoding="utf-8")
    profile(_pins({SERVER: [HOST]}))
    assert _verdicts(SERVER) == (False, False)


def test_managed_pins_are_not_copied_into_the_profile_on_save(profile, managed_dir):
    """save_config strips managed keys by dotted path: a managed pin must not survive a round trip
    into the profile's own config.yaml, where it would outlive the administrator's removal of it."""
    from hermes_cli.config import load_config, save_config
    (managed_dir / "config.yaml").write_text(_pins({"10.0.0.12": ["managed.home.example"]}), encoding="utf-8")
    home = profile("model:\n  default: test/model\n")
    save_config(load_config())
    assert "10.0.0.12" not in (home / "config.yaml").read_text(encoding="utf-8")
    (managed_dir / "config.yaml").write_text("{}\n", encoding="utf-8")
    _reset()
    assert _verdicts("10.0.0.12", host="managed.home.example") == (False, False)


def test_names_expand_env_refs(profile, monkeypatch):
    monkeypatch.setenv("PIN_TEST_HOST", HOST)
    profile(_pins({SERVER: ["${PIN_TEST_HOST}"]}))
    assert _verdicts(SERVER) == (True, True)


def test_unreadable_config_fails_closed(profile, monkeypatch):
    """A config.yaml that cannot be parsed must not read as "no pins": with the environment opting
    into private URLs, that would silently lift every pin."""
    monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
    profile("security:\n  allowed_private_hosts: [unclosed\n")
    assert _verdicts(OTHER) == (False, False)


def test_pinned_name_is_refused_when_only_a_proxy_could_resolve_it(profile, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    profile(_pins({SERVER: [HOST]}))
    with patch("socket.getaddrinfo", side_effect=socket.gaierror("no local DNS")):
        assert is_safe_url(f"https://{HOST}/") is False
        assert is_safe_url("https://unpinned.home.example/") is True  # unchanged: the proxy resolves it


def test_managed_pins_replace_the_profiles(profile, managed_dir):
    (managed_dir / "config.yaml").write_text(_pins({"10.0.0.12": ["managed.home.example"]}), encoding="utf-8")
    profile(_pins({SERVER: [HOST]}))
    assert _verdicts("10.0.0.12", host="managed.home.example") == (True, True)
    assert _verdicts(SERVER) == (False, False)  # not deep-merged into the managed map


def test_pins_follow_the_active_profile(profile):
    profile(_pins({SERVER: [HOST]}), name="pinned")
    assert _verdicts(SERVER) == (True, True)
    profile("security: {}\n", name="plain")
    assert _verdicts(SERVER) == (False, False)
