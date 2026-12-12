"""``gateway.room_link_allow_plaintext_lan``: plain-HTTP RoomLink on a trusted private network.

Two gateways on one LAN had no valid ``room_link_url``: the reachable ``http://192.168.x.x`` form was
refused and the accepted loopback form is unreachable from the other machine. The opt-in accepts
plain HTTP only toward private-network IP literals, classified as ``lan-plaintext``; the default
stays HTTPS-or-loopback.
"""

from __future__ import annotations

import pytest

from gateway.hosted_room_peer import HostedRoomPeerError, local_room_link_endpoint, validate_room_link_url


def _home(tmp_path, monkeypatch, gateway_yaml: str):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(f"gateway:\n{gateway_yaml}", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_ROOM_LINK_URL", raising=False)
    return home


_LAN_URLS = ["http://192.168.2.20:8642", "http://10.0.0.5:8642", "http://172.16.4.1:8642",
             "http://[fd12:3456::1]:8642", "http://169.254.10.10:8642"]


@pytest.mark.parametrize("url", _LAN_URLS)
def test_private_lan_http_is_refused_by_default_with_a_pointer_to_the_opt_in(tmp_path, monkeypatch, url):
    _home(tmp_path, monkeypatch, "  room_link_url: https://unused.example.test\n")
    with pytest.raises(HostedRoomPeerError, match="room_link_allow_plaintext_lan"):
        validate_room_link_url(url)


@pytest.mark.parametrize("url", _LAN_URLS)
def test_opted_in_gateway_accepts_private_lan_http_as_lan_plaintext(tmp_path, monkeypatch, url):
    _home(tmp_path, monkeypatch, "  room_link_allow_plaintext_lan: true\n")
    assert validate_room_link_url(url) == (url, "lan-plaintext")


@pytest.mark.parametrize("url", [
    "http://8.8.8.8:8642",  # public address
    "http://100.64.1.2:8642",  # carrier-grade NAT is not a private LAN
    "http://peer.local:8642",  # hostnames are never pinned to the LAN
    "http://nas.lan:8642",
    "http://0.0.0.0:8642",
    "http://224.0.0.1:8642",
])
def test_opt_in_never_widens_beyond_private_ip_literals(tmp_path, monkeypatch, url):
    _home(tmp_path, monkeypatch, "  room_link_allow_plaintext_lan: true\n")
    with pytest.raises(HostedRoomPeerError):
        validate_room_link_url(url)


def test_opt_in_keeps_tls_and_loopback_classification(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, "  room_link_allow_plaintext_lan: true\n")
    assert validate_room_link_url("https://192.168.2.20:8642")[1] == "tls"
    assert validate_room_link_url("http://127.0.0.1:8642")[1] == "loopback"


def test_opted_in_gateway_advertises_its_lan_endpoint(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch,
          "  room_link_url: http://192.168.2.20:8642\n  room_link_allow_plaintext_lan: true\n")
    assert local_room_link_endpoint() == {
        "available": True, "url": "http://192.168.2.20:8642", "transport_security": "lan-plaintext"}


def test_lan_endpoint_without_opt_in_stays_invalid_configuration(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, "  room_link_url: http://192.168.2.20:8642\n")
    assert local_room_link_endpoint() == {"available": False, "reason": "invalid_configuration"}


def test_named_profile_inherits_the_gateway_root_opt_in(tmp_path, monkeypatch):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    root = _home(tmp_path, monkeypatch, "  room_link_allow_plaintext_lan: true\n")
    profile = root / "profiles" / "reviewer"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("gateway: {}\n", encoding="utf-8")
    token = set_hermes_home_override(profile)
    try:
        assert validate_room_link_url("http://192.168.2.20:8642")[1] == "lan-plaintext"
    finally:
        reset_hermes_home_override(token)
