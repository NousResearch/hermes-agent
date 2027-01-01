"""Offline delivery through the email adapter's raw message parser and sender gate."""

from email.parser import BytesHeaderParser

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.email.adapter import EmailAdapter


@pytest.fixture
def deliver(monkeypatch):
    monkeypatch.setenv("EMAIL_ADDRESS", "agent@bot.test")
    monkeypatch.setenv("EMAIL_ALLOWED_USERS", "user@example.com")
    monkeypatch.setenv("EMAIL_AUTHSERV_ID", "mx.test")

    def receive(*fields, **settings):
        config = PlatformConfig.from_dict({"enabled": True, "require_authenticated_sender": True, **settings})
        adapter = EmailAdapter(config)
        headers = "".join(f"Authentication-Results: {field}\r\n" for field in fields)
        raw = f"From: User <user@example.com>\r\n{headers}Subject: hello\r\n\r\nTest".encode()
        preflight = adapter._message_metadata(b"1", BytesHeaderParser().parsebytes(raw))
        data = adapter._parse_fetched_message(b"1", raw)
        assert data and data["sender_addr"] == "user@example.com"
        assert preflight and preflight["sender_authenticated"] == data["sender_authenticated"]
        assert preflight["auth_reason"] == data["auth_reason"]
        assert adapter._sender_accepted(data["sender_addr"], data) == data["sender_authenticated"]
        return data["sender_authenticated"], data["auth_reason"]

    return receive


@pytest.mark.parametrize("pins", ["mx1.test, MX2.test", ["mx1.test", "MX2.test"]])
def test_exact_relay_pins_replace_the_environment_default(deliver, pins):
    # Rotating relays (#146956). Selecting the receiver must not select a lower field.
    for host in ("mx1.test", "mx2.test", "mx.test", "sub.mx2.test"):
        ok, _ = deliver(f"{host}; dkim=pass header.i=@example.com", authserv_id=pins)
        assert ok == (host in ("mx1.test", "mx2.test"))
    assert not deliver("mx1.test; dkim=none", "mx2.test; spf=pass smtp.mail=example.com", authserv_id=pins)[0]


def test_comma_separated_environment_pins(monkeypatch, deliver):
    monkeypatch.setenv("EMAIL_AUTHSERV_ID", "mx1.test,mx2.test")
    assert deliver("MX2.test (relay); dmarc=pass header.from=example.com")[0]


@pytest.mark.parametrize("pin", [
    "mx.example.org 1", "mx?west", "relay{01..02}.example.org",
    "mx.example.com:2525", "mx+relay.example.com", "mx.example.com/1", '"mx.example.com"',
])
def test_legacy_receiver_ids_remain_exact(deliver, monkeypatch, pin):
    monkeypatch.setenv("EMAIL_AUTHSERV_ID", pin)
    field = f"{pin.upper()}; dmarc=pass"
    assert deliver(field)[0]
    assert deliver(field, authserv_id=[pin])[0]
    assert not deliver(field, authserv_id="mx.example.com")[0]
    assert not deliver("mx.example.com; dmarc=pass")[0]


@pytest.mark.parametrize("wire", ['"mail  relay"', '"mail\r\n  relay"', '"mail \n relay"'])
def test_quoted_receiver_spaces_survive_unfolding(deliver, wire):
    field = f"{wire}; dmarc=pass"
    assert deliver(field, authserv_id='"mail  relay"')[0]
    assert not deliver(field, authserv_id='"mail relay"')[0]
    assert not deliver('"mail relay"; dmarc=pass', authserv_id=['"mail  relay"'])[0]


@pytest.mark.parametrize("separator", [" ", "  ", "\t", "\r\n  ", " \r\n\t"])
@pytest.mark.parametrize("suffix", ["", " (relay)", "(edge (inbound); v2)"])
def test_receiver_version_separator(deliver, separator, suffix):
    field = f"mx.example.org{separator}1{suffix}; dmarc=pass"
    assert deliver(field, authserv_id="mx.example.org 1")[0]
    assert not deliver(field, authserv_id="mx.example.org")[0]
    assert not deliver(field, authserv_id="mx.example.org 2")[0]


@pytest.mark.parametrize("suffix", ["", " (relay)"])
def test_version_separator_preserves_quoted_spaces(deliver, suffix):
    field = f'"mail  relay"\r\n\t01{suffix}; dmarc=pass'
    assert deliver(field, authserv_id='"mail  relay" 01')[0]
    assert not deliver(field, authserv_id='"mail relay" 01')[0]
    assert not deliver(field, authserv_id='"mail  relay" 1')[0]
    assert not deliver("mx.example.org (relay) 1; dmarc=pass", authserv_id="mx.example.org 1")[0]


@pytest.mark.parametrize("literal, other", [
    ("mx.example.org 1", "mx.example.org"),
    ("mx.example.org 1", "mx.example.org 2"),
    ("mx?west", "mx1west"),
    ("relay{01..02}.example.org", "relay01.example.org"),
])
def test_legacy_pins_are_never_patterns(deliver, literal, other):
    for pins in (literal, [literal]):
        assert not deliver(f"{other}; dmarc=pass", authserv_id=pins)[0]


@pytest.mark.parametrize("separator", ["  ", "\t", " \t "])
def test_configured_version_separator_matches_wire(deliver, separator):
    pin = f'"mail  relay"{separator}1'
    assert deliver('"mail  relay" 1; dmarc=pass', authserv_id=pin)[0]
    assert not deliver('"mail relay" 1; dmarc=pass', authserv_id=pin)[0]
    assert not deliver('"mail  relay" 2; dmarc=pass', authserv_id=pin)[0]


def test_receiver_length_is_bounded_independently_of_dns(deliver):
    pin = "x" * 1024
    assert deliver(f"{pin}; dmarc=pass", authserv_id=pin)[0]
    assert not deliver("mx.test; dmarc=pass", authserv_id=["mx.test", pin + "x"])[0]


@pytest.mark.parametrize("as_csv", [False, True])
def test_receiver_count_includes_duplicate_entries(deliver, as_csv):
    for count in (1024, 1025):
        pins = ["mx.test"] * count
        value = ",".join(pins) if as_csv else pins
        assert deliver("mx.test; dmarc=pass", authserv_id=value)[0] == (count == 1024)


def test_quoted_comma_is_not_a_receiver_separator(deliver):
    pins = '"a.test,b.test", mx.test'
    assert deliver('"a.test,b.test"; dmarc=pass', authserv_id=pins)[0]
    assert deliver("mx.test; dmarc=pass", authserv_id=pins)[0]
    for part in ("a.test", "b.test"):
        assert not deliver(f"{part}; dmarc=pass", authserv_id=pins)[0]


@pytest.mark.parametrize("invalid", ['"unterminated,mx.test', 'mx.test,""', 'mx.test,bad name',
                                     "mx.test,mx\nother", "mx.test,é.test", "mx.test,mx.example v1"])
def test_invalid_ids_reject_the_whole_list(deliver, invalid):
    assert not deliver("mx.test; dmarc=pass", authserv_id=invalid)[0]


@pytest.mark.parametrize("invalid", ["mx.test,", "mx.test,*.test", ["mx.test", 42], [], "mx.test;other"])
def test_invalid_pin_sets_never_fall_back_to_the_environment(deliver, invalid):
    assert not deliver("mx.test; dmarc=pass header.from=example.com", authserv_id=invalid)[0]


@pytest.mark.parametrize("fields", [
    (),  # Zoho and internal delivery without a receiver verdict
    ("mx.test; dkim=none; auth=pass smtp.mailfrom=user@example.com",),  # Mailcow
    ("mx.test; auth=pass smtp.auth=user@example.com",),
    ("mx.test; spf=none", "mx.test; dkim=pass header.d=example.com"),  # split results
])
def test_unusable_verdict_is_rejected_without_copying_mail_into_logs(deliver, fields):
    ok, reason = deliver(*fields)
    assert not ok
    assert "user@example.com" not in reason
