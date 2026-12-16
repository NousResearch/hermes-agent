"""``security.allowed_private_networks`` opens named private blocks without ``allow_private_urls``.

The list is matched against every resolved answer, at pre-flight (``is_safe_url``) and again at
TCP connect (``_resolved_http_connect_ips``, used by the SSRF-safe httpx clients), so a name is
never trusted for what it resolves to. Loopback, link-local, unspecified and cloud-metadata
destinations stay blocked whatever the list says, and a managed ``allow_private_urls: false`` pin
keeps the profile's own list from opening anything. Each test reads a real ``config.yaml`` in a
temporary profile home; only DNS is mocked.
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

LISTED = "192.168.50.20"
URL = "https://skills.home.example/.well-known/skills/index.json"
HOST = "skills.home.example"


def _resolves_to(*ips):
    return patch(
        "socket.getaddrinfo",
        return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ips],
    )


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


def _allowlist(*entries: str) -> str:
    return "security:\n  allowed_private_networks:\n" + "".join(f"    - '{e}'\n" for e in entries)


def _verdicts(*ips: str) -> tuple[bool, bool]:
    """(pre-flight verdict, connect-time verdict) for HOST resolving to *ips*."""
    with _resolves_to(*ips):
        preflight = is_safe_url(URL)
        try:
            _resolved_http_connect_ips(HOST, 443, "https")
            connect = True
        except SSRFConnectionBlocked:
            connect = False
    return preflight, connect


def test_listed_address_opens_and_its_neighbours_stay_blocked(profile):
    assert _verdicts(LISTED) == (False, False)  # the guard's default, before any list
    profile(_allowlist(f"{LISTED}/32"))
    assert _verdicts(LISTED) == (True, True)
    assert _verdicts("192.168.50.21") == (False, False)
    with _resolves_to(LISTED):
        assert _resolved_http_connect_ips(HOST, 443, "https") == [LISTED]
        assert is_safe_url(f"http://{LISTED}:8080/") is True  # the literal IP is the same host


def test_every_answer_must_be_listed(profile):
    # A rebinding or split-horizon answer set that adds one unlisted private address is refused
    # whole, at pre-flight and at connect: the name gains nothing from its listed sibling.
    profile(_allowlist("192.168.50.0/24"))
    assert _verdicts("192.168.50.20", "10.0.0.5") == (False, False)
    assert _verdicts("192.168.50.20", "192.168.50.21") == (True, True)


@pytest.mark.parametrize(("entries", "ip"), [
    (["100.64.0.0/10"], "100.100.100.200"),  # Alibaba metadata sits inside CGNAT
    (["fd00::/8"], "fd00:ec2::254"),  # AWS IPv6 IMDS sits inside ULA
    (["fd00::/8"], "fd00:ec2::23"),  # AWS EKS Pod Identity Agent (IPv6)
    (["fd20::/16"], "fd20:ce::254"),  # GCP metadata on IPv6-only instances
    (["169.254.0.0/16"], "169.254.169.254"),  # link-local entry is dropped
    (["127.0.0.0/8"], "127.0.0.1"),  # loopback entry is dropped
    (["0.0.0.0/0"], "10.1.2.3"),  # catch-all overlaps the unspecified address
    (["::/0"], "fd12::1"),
    (["fe80::/10"], "fe80::1"),
])
def test_floor_and_undeclarable_classes_stay_blocked(profile, entries, ip):
    profile(_allowlist(*entries, f"{LISTED}/32"))
    assert _verdicts(ip) == (False, False)
    assert _verdicts(LISTED) == (True, True)  # a valid sibling entry still applies


def test_metadata_hostname_stays_blocked_under_a_covering_entry(profile):
    profile(_allowlist("100.64.0.0/10", "10.0.0.0/8"))
    with _resolves_to("10.0.0.1"):
        assert is_safe_url("http://metadata.google.internal/computeMetadata/v1/") is False


@pytest.mark.parametrize(("entries", "ip", "allowed"), [
    ([f"{LISTED}/32"], f"::ffff:{LISTED}", True),  # IPv4-mapped answer matches its IPv4 entry
    ([f"{LISTED}/32"], "64:ff9b::c0a8:3214", True),  # NAT64 answer carrying LISTED
    (["64:ff9b::/96"], "64:ff9b::a00:5", False),  # a wrapper-prefix entry excuses nothing inside
    (["::ffff:0:0/96"], "::ffff:10.0.0.5", False),
    (["64:ff9b:1::/96"], "64:ff9b:1::7f00:1", False),  # local-use NAT64 carrying 127.0.0.1: entry dropped
    (["2002::/16"], "2002:a00:5::1", False),  # 6to4 carrying 10.0.0.5: entry dropped
])
def test_ipv6_wrappers_match_by_the_ipv4_they_carry(profile, entries, ip, allowed):
    profile(_allowlist(*entries))
    assert _verdicts(ip) == (allowed, allowed)


def test_single_string_form_and_unparseable_entries(profile):
    profile(f"security:\n  allowed_private_networks: '{LISTED}'\n")
    assert _verdicts(LISTED) == (True, True)
    profile(_allowlist("nas.home.example", "not-a-cidr", f"{LISTED}/32"), name="other")
    assert _verdicts(LISTED) == (True, True)
    assert _verdicts("192.168.50.21") == (False, False)


def test_public_only_clients_ignore_the_list(profile):
    profile(_allowlist(f"{LISTED}/32"))
    with _resolves_to(LISTED), pytest.raises(SSRFConnectionBlocked, match="public addresses"):
        _resolved_http_connect_ips(HOST, 443, "https", public_only=True)


def test_profiles_keep_their_own_lists(managed_dir, tmp_path):
    """One process serves many profiles: switching the bound home with no cache reset in between,
    the first profile's list must not open hosts for the next (nor the next's close them for it)."""
    homes = {}
    for name, body in (("lab", _allowlist(f"{LISTED}/32")), ("public-bot", "security: {}\n")):
        homes[name] = tmp_path / name
        homes[name].mkdir()
        (homes[name] / "config.yaml").write_text(body, encoding="utf-8")
    results = []
    for name in ("lab", "public-bot", "lab"):
        token = set_hermes_home_override(homes[name])
        try:
            results.append(_verdicts(LISTED))
        finally:
            reset_hermes_home_override(token)
    assert results == [(True, True), (False, False), (True, True)]


def test_an_entry_with_host_bits_set_is_refused(profile, caplog):
    """``192.168.50.20/24`` could mean the host or its /24: it opens neither, and says so."""
    with caplog.at_level(logging.WARNING, logger="utils.url_safety"):
        profile(_allowlist("192.168.50.20/24"))
        assert _verdicts("192.168.50.7") == (False, False)
        assert _verdicts(LISTED) == (False, False)
    assert "host bits are set" in caplog.text and "192.168.50.0/24" in caplog.text


@pytest.mark.parametrize("value", ["{192.168.50.0/24: true}", "3232248340"])
def test_a_list_of_the_wrong_type_is_warned(profile, caplog, value):
    with caplog.at_level(logging.WARNING, logger="utils.url_safety"):
        profile(f"security:\n  allowed_private_networks: {value}\n")
        assert _verdicts(LISTED) == (False, False)
    assert "expected a list of CIDR blocks" in caplog.text


def test_a_security_section_that_is_not_a_mapping_is_warned(profile, caplog):
    with caplog.at_level(logging.WARNING, logger="utils.url_safety"):
        profile("security:\n  - allowed_private_networks\n")
        assert _verdicts(LISTED) == (False, False)
    assert "expected a mapping" in caplog.text


def test_a_dropped_entry_is_warned_once_not_on_every_check(profile, caplog):
    with caplog.at_level(logging.WARNING, logger="utils.url_safety"):
        profile(_allowlist("not-a-cidr", f"{LISTED}/32"))
        for _ in range(3):
            assert _verdicts(LISTED) == (True, True)
    assert caplog.text.count("not-a-cidr") == 1


def test_the_check_expands_only_the_security_section(profile, caplog):
    """A ref elsewhere in config.yaml is not the guard's to expand (or to warn about on every fetch)."""
    with caplog.at_level(logging.WARNING):
        profile(_allowlist(f"{LISTED}/32") + "model:\n  api_key: '${vault:pin-test/key}'\n")
        assert _verdicts(LISTED) == (True, True)
    assert "pin-test/key" not in caplog.text


def test_env_false_does_not_disable_the_list(profile, monkeypatch):
    monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "false")
    profile(_allowlist(f"{LISTED}/32"))
    assert _verdicts(LISTED) == (True, True)


def _write_managed(md: Path, body: str) -> None:
    (md / "config.yaml").write_text(body, encoding="utf-8")
    _reset()


def test_managed_false_pin_ignores_the_profile_list(profile, managed_dir):
    profile(_allowlist(f"{LISTED}/32"))
    _write_managed(managed_dir, "security:\n  allow_private_urls: false\n")
    assert _verdicts(LISTED) == (False, False)
    # ...but a list the administrator sets alongside the pin applies.
    _write_managed(managed_dir, "security:\n  allow_private_urls: false\n"
                                "  allowed_private_networks:\n    - 192.168.50.0/24\n")
    assert _verdicts(LISTED) == (True, True)


def test_managed_list_replaces_the_profile_list(profile, managed_dir):
    profile(_allowlist("192.168.50.0/24"))
    _write_managed(managed_dir, "security:\n  allowed_private_networks: []\n")
    assert _verdicts(LISTED) == (False, False)
