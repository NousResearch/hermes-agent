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
    "fd20:ce::254", "fd00:ec2::23",            # GCP metadata, EKS Pod Identity (IPv6)
    "224.0.0.1", "255.255.255.255",            # multicast, broadcast
    "64:ff9b:1::7f00:1",                       # local-use NAT64 carrying 127.0.0.1
    "2002:7f00:1::1",                          # 6to4 carrying 127.0.0.1
    "2001:0:4136:e378:8000:63bf:80ff:fffe",    # Teredo
    "::7f00:1",                                # IPv4-compatible 127.0.0.1
])
def test_an_unpinnable_server_blocks_its_names(profile, server):
    """The names under a server that cannot be pinned are pinned to nothing, not un-pinned: with
    ``allow_private_urls`` on, dropping the entry would let them resolve anywhere."""
    profile(_pins({server: [HOST]}, extra="  allow_private_urls: true\n"))
    assert _verdicts(server) == (False, False)
    assert _verdicts(OTHER) == (False, False)
    assert _verdicts(OTHER, host="unpinned.home.example") == (True, True)


@pytest.mark.parametrize("server", ["192.168.50.0/24", "not-an-ip", "${PIN_TEST_UNSET_SERVER}"])
def test_server_must_be_one_address(profile, server):
    profile(_pins({server: [HOST]}, extra="  allow_private_urls: true\n"))
    assert _verdicts(SERVER) == (False, False)
    assert _verdicts(OTHER) == (False, False)


def test_an_entry_without_a_server_blocks_its_names(profile, caplog):
    """A ``sever:`` typo leaves the names without a server: blocked and warned, never un-pinned."""
    with caplog.at_level(logging.WARNING, logger="utils.url_safety"):
        profile(f"security:\n  allow_private_urls: true\n  allowed_private_hosts:\n"
                f"    - sever: '{SERVER}'\n      names: ['{HOST}']\n")
        assert _verdicts(SERVER) == (False, False)
    assert "sever" in caplog.text


@pytest.mark.parametrize("host", [
    "3232248340", "0xc0a83214", "192.168.50", "0300.0250.062.024",  # IPv4 spellings a resolver accepts
    "none", "1",                                                     # str() of YAML null and 1
    "strasse.home.example",                                          # IDNA 2003 reading of straße
])
def test_names_a_pin_cannot_hold_open_nothing(profile, host):
    """Address spellings, non-strings and IDNA deviation characters are dropped, so the name they
    would have become stays under the ordinary verdict; the valid name beside them still works."""
    profile(f"security:\n  allowed_private_hosts:\n    - server: '{SERVER}'\n      names:\n"
            f"        - '3232248340'\n        - '0xc0a83214'\n        - '192.168.50'\n"
            f"        - '0300.0250.062.024'\n        - null\n        - 1\n        - 'straße.home.example'\n"
            f"        - '{HOST}'\n")
    assert _verdicts(SERVER, host=host) == (False, False)
    assert _verdicts(SERVER) == (True, True)


@pytest.mark.parametrize("body", [
    "  allowed_private_hosts: skills.home.example\n",                      # a string
    f"  allowed_private_hosts:\n    '{SERVER}': [skills.home.example]\n",  # the old map format
    "  allowed_private_hosts:\n    - skills.home.example\n",              # an entry that is no mapping
])
def test_a_malformed_pin_setting_refuses_every_request(profile, body, caplog):
    """An unusable value cannot say which names it meant to pin, so nothing is fetched until it is
    fixed, even a public name and without ``allow_private_urls``; it is warned once."""
    with caplog.at_level(logging.WARNING, logger="utils.url_safety"):
        profile("security:\n" + body)
        assert _verdicts("93.184.216.34", host="example.com") == (False, False)
        assert _verdicts("93.184.216.34", host="example.com") == (False, False)
    assert caplog.text.count("must be a list") + caplog.text.count("entry 'skills.home.example' is not") == 1


@pytest.mark.parametrize("value", ["{}", "[]", "null", "''"])
def test_an_empty_pin_setting_is_unset(profile, value):
    """``save_config`` can leave ``{}`` where a managed value was stripped: it pins nothing."""
    profile(f"security:\n  allowed_private_hosts: {value}\n")
    assert _verdicts("93.184.216.34", host="example.com") == (True, True)


def test_silently_dropped_pin_parts_are_warned(profile, caplog):
    with caplog.at_level(logging.WARNING, logger="utils.url_safety"):
        profile(f"security:\n  allowed_private_hosts:\n    - server: '{SERVER}'\n      names: []\n"
                f"    - server: '{OTHER}'\n      name: ['{HOST}']\n")
        is_safe_url("https://example.com/")
    assert "lists no names" in caplog.text and "unknown keys ['name']" in caplog.text


def test_under_a_managed_false_pin_profile_pins_only_restrict(profile, managed_dir):
    """A managed ``allow_private_urls: false`` closes private space, so a profile pin no longer opens
    its server; it still binds its name, so a spoofed public answer is refused too."""
    (managed_dir / "config.yaml").write_text("security:\n  allow_private_urls: false\n", encoding="utf-8")
    profile(_pins({SERVER: [HOST]}))
    assert _verdicts(SERVER) == (False, False)
    assert _verdicts("93.184.216.34") == (False, False)
    assert _verdicts("93.184.216.34", host="example.com") == (True, True)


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


def test_unreadable_config_fails_closed(profile, monkeypatch, caplog):
    """A config.yaml that cannot be parsed, with no last good copy, must not read as "no pins": with
    the environment opting into private URLs, that would silently lift every pin. The refusal is
    logged without the URL, which may carry a signed query string."""
    monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
    profile("security:\n  allowed_private_hosts: [unclosed\n")
    with caplog.at_level(logging.WARNING, logger="utils.url_safety"):
        assert _verdicts(OTHER) == (False, False)
        with _resolves_to("93.184.216.34"):
            assert is_safe_url("https://example.com/x?sig=PIN-TEST-SECRET") is False
    assert "PIN-TEST-SECRET" not in caplog.text


def test_unreadable_config_keeps_defaults_without_allow_private_urls(profile):
    """Without ``allow_private_urls`` the defaults are the strictest reading of an unknown policy,
    so an unparseable config.yaml must not stop public fetches for everyone."""
    profile("model: [unclosed\n")
    assert _verdicts("93.184.216.34", host="example.com") == (True, True)
    assert _verdicts(OTHER, host="nas.home.example") == (False, False)


def test_unreadable_config_serves_its_last_good_pins(profile, monkeypatch):
    """A torn write mid-edit keeps the pins the file had: the last good copy still binds."""
    monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
    home = profile(_pins({SERVER: [HOST]}))
    assert _verdicts(SERVER) == (True, True)
    (home / "config.yaml").write_text("security:\n  allowed_private_hosts: [unclosed\n", encoding="utf-8")
    assert _verdicts(SERVER) == (True, True)
    assert _verdicts(OTHER) == (False, False)


def test_a_fixed_config_applies_without_a_restart(managed_dir, tmp_path, monkeypatch):
    """Outside a profile override the policy is cached for the process, but never an unknown one."""
    monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
    home = tmp_path / "default-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("security: [unclosed\n", encoding="utf-8")
    _reset()
    assert _verdicts(SERVER) == (False, False)
    (home / "config.yaml").write_text(_pins({SERVER: [HOST]}), encoding="utf-8")
    assert _verdicts(SERVER) == (True, True)
    assert _verdicts(OTHER) == (False, False)


def test_a_config_read_that_raises_is_an_unknown_policy(profile, monkeypatch, caplog):
    """A read that raises instead of returning a fallback degrades like an unreadable file: public
    fetches go on, and with ``allow_private_urls`` in effect everything is refused, logged without
    the URL."""
    profile("security: {}\n")
    monkeypatch.setattr("hermes_cli.config.read_raw_config", lambda: (_ for _ in ()).throw(RuntimeError("no file")))
    assert _verdicts("93.184.216.34", host="example.com") == (True, True)
    monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
    _reset()
    with caplog.at_level(logging.WARNING, logger="utils.url_safety"), _resolves_to("93.184.216.34"):
        assert is_safe_url("https://example.com/x?sig=PIN-TEST-SECRET") is False
    assert "PIN-TEST-SECRET" not in caplog.text


def test_unreadable_managed_config_fails_closed(profile, managed_dir):
    """A managed config.yaml that cannot be parsed must not silently drop the administrator's pins
    while the profile opts into private URLs."""
    (managed_dir / "config.yaml").write_text("security:\n  allowed_private_hosts: [unclosed\n", encoding="utf-8")
    profile("security:\n  allow_private_urls: true\n")
    assert _verdicts(OTHER) == (False, False)
    assert _verdicts("93.184.216.34", host="example.com") == (False, False)


def test_unreadable_managed_config_keeps_defaults_without_allow_private_urls(profile, managed_dir):
    (managed_dir / "config.yaml").write_text("security: [unclosed\n", encoding="utf-8")
    profile("model:\n  default: test/model\n")
    assert _verdicts("93.184.216.34", host="example.com") == (True, True)


def test_pinned_name_is_refused_when_only_a_proxy_could_resolve_it(profile, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    profile(_pins({SERVER: [HOST]}))
    with patch("socket.getaddrinfo", side_effect=socket.gaierror("no local DNS")):
        assert is_safe_url(f"https://{HOST}/") is False
        assert is_safe_url("https://unpinned.home.example/") is True  # unchanged: the proxy resolves it


def test_managed_pins_open_and_profile_pins_still_restrict(profile, managed_dir):
    """Managed pins replace the profile's as the ones that open a server; the profile's keep binding
    their names, and a name pinned in both must reach a server both list."""
    (managed_dir / "config.yaml").write_text(
        _pins({"10.0.0.12": ["managed.home.example", "both.home.example"]}), encoding="utf-8")
    profile(_pins({SERVER: [HOST, "both.home.example"]}))
    assert _verdicts("10.0.0.12", host="managed.home.example") == (True, True)
    assert _verdicts(SERVER) == (False, False)          # the profile pin does not open its server
    assert _verdicts("93.184.216.34") == (False, False)  # but still refuses a spoofed answer
    assert _verdicts("10.0.0.12", host="both.home.example") == (False, False)
    assert _verdicts(SERVER, host="both.home.example") == (False, False)


def test_an_empty_managed_pin_list_still_takes_over_from_the_profile(profile, managed_dir):
    """A managed ``allowed_private_hosts: []`` is the administrator saying "no pins open anything",
    as a managed ``allowed_private_networks: []`` replaces the profile's list."""
    (managed_dir / "config.yaml").write_text("security:\n  allowed_private_hosts: []\n", encoding="utf-8")
    profile(_pins({SERVER: [HOST]}))
    assert _verdicts(SERVER) == (False, False)
    assert _verdicts("93.184.216.34") == (False, False)  # the profile pin still restricts


def test_pins_follow_the_active_profile(managed_dir, tmp_path):
    """Two profiles in one process (a multiplex gateway): switching the bound home, with no cache
    reset in between, applies the second profile's pins, not the first's."""
    homes = {}
    for name, body in (("pinned", _pins({SERVER: [HOST]})), ("other", _pins({OTHER: [HOST]}))):
        homes[name] = tmp_path / name
        homes[name].mkdir()
        (homes[name] / "config.yaml").write_text(body, encoding="utf-8")
    results = []
    for name in ("pinned", "other", "pinned"):
        token = set_hermes_home_override(homes[name])
        try:
            results.append((_verdicts(SERVER), _verdicts(OTHER)))
        finally:
            reset_hermes_home_override(token)
    pinned, other = ((True, True), (False, False)), ((False, False), (True, True))
    assert results == [pinned, other, pinned]


def test_the_guarded_httpx_client_refuses_a_spoofed_answer(profile):
    """The real connect path: an SSRF-safe client re-resolves at connect and refuses the answer."""
    import httpx
    from utils.url_safety import create_ssrf_safe_client
    profile(_pins({SERVER: [HOST]}))
    with _resolves_to(OTHER), create_ssrf_safe_client() as client:
        with pytest.raises((SSRFConnectionBlocked, httpx.HTTPError), match="possible DNS spoofing"):
            client.get(f"https://{HOST}/index.json")


def test_pinned_name_behind_a_fake_ip_proxy_is_blocked_without_a_spoof_warning(profile, caplog):
    """A fake-ip TUN proxy answers with its sentinel and dials the real target itself, so the pin
    cannot be checked: the name is blocked, and the log says why instead of crying spoofing."""
    profile(_pins({SERVER: [HOST]}, extra="  fake_ip_ranges: ['198.18.0.0/15']\n"))
    with caplog.at_level(logging.WARNING, logger="utils.url_safety"):
        assert _verdicts("198.18.0.7") == (False, False)
    assert "Possible DNS spoofing" not in caplog.text and "fake_ip_ranges" in caplog.text
