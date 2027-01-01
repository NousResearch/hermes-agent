"""Offline delivery through the email adapter's raw message parser and sender gate."""

from base64 import b64encode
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


def test_split_diagnostic_requires_the_same_receiver(deliver):
    for other in ("other.test; dmarc=pass", "invalid ("):
        ok, reason = deliver("mx.test; spf=none", other)
        assert not ok and "split_authserv_ids" not in reason


@pytest.mark.parametrize("negative", ["dmarc=fail", "spf=softfail", "dkim=fail", "spf=temperror"])
def test_conflicting_fields_reject_in_both_orders(deliver, negative):
    policy = {"split_authserv_ids": ["mx.test"]}
    later = "mx.test; dkim=pass header.d=example.com"
    for prefix in ((), ("mx.test; bimi=none",)):
        assert not deliver(*prefix, f"mx.test; {negative}", later, **policy)[0]
        assert not deliver(*prefix, later, f"mx.test; {negative}", **policy)[0]


def test_split_domain_results_ignore_unselected_submission_auth(deliver):
    fields = ("mx.test; auth=fail", "mx.test; dkim=pass header.d=example.com")
    assert deliver(*fields, split_authserv_ids=["mx.test"])[0]


def test_one_stamp_keeps_independent_signatures(deliver):
    stamp = "mx.test; dkim=fail header.d=other.test; dkim=pass header.i=@example.com"
    assert deliver(stamp, split_authserv_ids=["mx.test"])[0]


def test_split_results_share_the_normalized_receiver_version(deliver):
    settings = {"authserv_id": "mx.test 1", "split_authserv_ids": ["mx.test 1"]}
    first = "mx.test\t1; spf=none"
    assert deliver(first, "mx.test\r\n  1; dmarc=pass", **settings)[0]
    assert not deliver(first, "mx.test\r\n  2; dmarc=pass", **settings)[0]


def test_infomaniak_split_results(deliver):
    # #103093, comment 6173604769. Normalize the mailbox to the test sender.
    fields = ("mx.infomaniak.com; dmarc=none", "mx.infomaniak.com; dkim=pass header.d=example.com",
              "mx.infomaniak.com; spf=pass smtp.mailfrom=user@example.com")
    assert not deliver(*fields, authserv_id="mx.infomaniak.com")[0]
    assert deliver(*fields, authserv_id="mx.infomaniak.com", split_authserv_ids=["mx.infomaniak.com"])[0]


def test_explicit_split_results_stay_with_one_receiver(deliver):
    policy = {"authserv_id": "mx.test,other.test", "split_authserv_ids": ["mx.test"]}
    # Fastmail-style separate verdicts, with the usable one in the fourth field.
    fields = ("mx.test; bimi=none", "mx.test; dmarc=none", "mx.test; spf=none",
              "MX.test; dkim=pass header.d=example.com")
    assert not deliver(*fields)[0]
    assert deliver(*fields, **policy)[0]
    assert not deliver(fields[0], "other.test; dmarc=pass", **policy)[0]
    assert not deliver("other.test; dkim=none", "other.test; dmarc=pass", **policy)[0]
    assert not deliver("mx.test; dmarc=none", "mx.test; dmarc=pass", **policy)[0]
    assert not deliver("mx.test; spf=none", "mx.test; spf=pass smtp.mailfrom=example.com", **policy)[0]
    assert not deliver(*([fields[0]] * 8 + [fields[-1]]), **policy)[0]


@pytest.mark.parametrize("separator", ["Received: by mx.test", "Subject: message", "X-Route: internal"])
def test_intervening_header_ends_the_receiver_block(deliver, separator):
    assert not deliver("mx.test; spf=none\r\n" + separator, "mx.test; dmarc=pass",
                       split_authserv_ids=["mx.test"])[0]


def test_split_opt_in_does_not_change_single_field_alignment(deliver):
    field = "mx.test; spf=softfail; dkim=pass header.d=example.com"
    assert deliver(field)[0]
    assert deliver(field, split_authserv_ids=["mx.test"])[0]


def test_same_id_diagnostic_never_grants_access(deliver):
    ok, reason = deliver("mx.test; spf=none", "mx.test; dkim=pass header.d=example.com")
    assert not ok and "split_authserv_ids" in reason and "example.com" not in reason


@pytest.mark.parametrize("head", ["dkim", "dmarc=", "spf/1=pass", "dkim2=pass", "spf=???"])
def test_unrecognized_verdict_cannot_be_completed_by_a_later_field(deliver, head):
    assert not deliver(f"mx.test; {head}", "mx.test; dkim=pass header.d=example.com",
                       split_authserv_ids=["mx.test"])[0]


@pytest.mark.parametrize("host", ["phl-mx-03", "stl-mx-04"])
def test_fastmail_auxiliary_fields_before_verdict(deliver, host):
    # Four contiguous fields as reported in #148207. dkim2 accompanies a standard verdict.
    pins = ["phl-mx-03.messagingengine.com", "stl-mx-04.messagingengine.com"]
    fields = [f"{host}.messagingengine.com; {clause}" for clause in (
        "x-csa=none; x-me-sender=pass", "bimi=skipped", "arc=none",
        "dkim2=pass header.d=example.com; dkim=pass header.d=example.com",
    )]
    assert not deliver(*fields, authserv_id=pins)[0]
    policy = {"authserv_id": pins, "split_authserv_ids": pins}
    assert deliver(*fields, **policy)[0]
    assert deliver(*fields, f"{host}.messagingengine.com; bimi=none", **policy)[0]


def test_oversized_unread_survives_normal_uid_eviction(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock
    from plugins.platforms.email.adapter import _MAX_PREAUTH_HEADER_BYTES, _PREAUTH_FETCH

    adapter = EmailAdapter(PlatformConfig(enabled=True, extra={
        "authserv_id": "mx.test", "split_authserv_ids": ["mx.test"],
    }))
    adapter._seen_uids_max = 4
    headers = (b"From: user@example.com\r\nAuthentication-Results: mx.test; dmarc=none\r\n"
               b"Authentication-Results: mx.test; dkim=pass header.d=example.com\r\n\r\n")
    calls = []

    def uid(command, *args):
        if command == "search":
            return "OK", [b"1 2 3 4 5 6" if not calls else b"1 7"]
        key, spec = args
        calls.append((key, spec))
        raw = headers
        if key == b"1" and spec != _PREAUTH_FETCH:
            raw += b"x" * _MAX_PREAUTH_HEADER_BYTES
        return "OK", [(key, raw)]

    monkeypatch.setattr(adapter, "_inbox", lambda: nullcontext(Mock(uid=uid)))
    for expected in ([b"2", b"3", b"4", b"5", b"6"], [b"7"]):
        batch = adapter._fetch_new_messages(lambda data: data["sender_authenticated"])
        assert [msg["uid"] for msg in batch] == expected
    assert [key for key, _ in calls].count(b"1") == 2
    assert (b"1", "(RFC822)") not in calls


def test_split_preflight_preserves_header_boundaries_and_rejects_before_body(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock
    from plugins.platforms.email.adapter import _MAX_PREAUTH_HEADER_BYTES

    monkeypatch.setenv("EMAIL_AUTHSERV_ID", "mx.test")
    config = PlatformConfig.from_dict({"enabled": True, "split_authserv_ids": ["mx.test"]})
    adapter = EmailAdapter(config)
    first = b"From: user@example.com\r\nAuthentication-Results: mx.test; spf=none\r\n"
    last = b"Authentication-Results: mx.test; dkim=pass header.d=example.com\r\n\r\n"
    headers = {b"1": first + b"X-Other: boundary\r\n" + last, b"2": first + last,
               b"3": first + last + b"x" * _MAX_PREAUTH_HEADER_BYTES}
    downloaded = []

    def uid(command, *args):
        if command == "search":
            return "OK", [b"1 2 3"]
        if command == "store":
            return "OK", [b""]
        key, spec = args
        if spec == "(RFC822)":
            downloaded.append(key)
            return "OK", [(key, headers[key] + b"hello")]
        if "HEADER.FIELDS" in spec:
            return "OK", [(key, first + last)]
        assert spec == f"(BODY.PEEK[HEADER]<0.{_MAX_PREAUTH_HEADER_BYTES + 1}>)"
        return "OK", [(key, headers[key])]

    monkeypatch.setattr(adapter, "_inbox", lambda: nullcontext(Mock(uid=uid)))
    messages = adapter._fetch_new_messages(lambda data: data["sender_authenticated"])
    assert downloaded == [b"2"]
    assert len(messages) == 1 and messages[0]["sender_authenticated"]


@pytest.mark.parametrize("mode, expected_fetches, accepted, consumed", [
    ("ordinary", 1, True, False),
    ("single", 1, True, False),
    ("different", 1, True, False),
    ("visible", 1, False, True),
    ("adjacent", 2, True, False),
    ("encoded", 2, True, False),
    ("separated", 2, False, True),
    ("oversize", 2, False, False),
    ("missing", 2, False, False),
    ("empty", 2, False, False),
    ("blank", 2, False, False),
    ("transient", 2, False, False),
    ("first_refused", 1, False, False),
])
@pytest.mark.parametrize("pins", [["plain.test", "split.test"], ["split.test"]])
def test_receiver_preflight(mode, expected_fetches, accepted, consumed, pins):
    from unittest.mock import Mock
    from plugins.platforms.email.adapter import _MAX_PREAUTH_HEADER_BYTES, _PREAUTH_FETCH, _SPLIT_PREAUTH_FETCH

    adapter = EmailAdapter(PlatformConfig(enabled=True, extra={
        "authserv_id": pins, "split_authserv_ids": ["split.test"],
        "allow_encoded_auth_results": ["split.test"],
    }))
    first = b"Authentication-Results: split.test; spf=none\r\n"
    last = b"Authentication-Results: split.test; dkim=pass header.d=example.com\r\n"
    if mode == "ordinary":
        if "plain.test" not in pins:
            accepted, consumed = False, True
        first = b"Authentication-Results: plain.test; dmarc=pass\r\n"
    elif mode == "single":
        first = b""
    elif mode == "encoded":
        first = b"Authentication-Results: =?UTF-8?Q?split.test=3B_spf=3Dnone?=\r\n"
    prefix = b"From: user@example.com\r\n" + first
    if mode == "different":
        prefix = prefix.replace(b"spf=none", b"dmarc=pass")
        last = last.replace(b"split.test", b"plain.test")
    elif mode == "visible":
        prefix = first + b"From: user@example.com\r\n"
    filtered = prefix + last + b"\r\n"
    full = filtered
    if mode == "separated":
        full = prefix + b"Received: by interposed.test\r\n" + last + b"\r\n"
    elif mode in ("ordinary", "oversize", "single", "different", "visible"):
        full = b"X-Large: " + b"x" * _MAX_PREAUTH_HEADER_BYTES + b"\r\n" + filtered

    def fetch(command, uid, spec):
        assert command == "fetch" and uid == b"1"
        if mode == "first_refused":
            return "NO", []
        if spec == _PREAUTH_FETCH:
            return "OK", [(uid, filtered)]
        assert spec == _SPLIT_PREAUTH_FETCH
        if mode in ("empty", "blank"):
            return "OK", [(uid, b"" if mode == "empty" else b"\r\n")]
        if mode == "missing":
            return "OK", []
        if mode == "transient":
            return "NO", []
        return "OK", [(uid, full[:_MAX_PREAUTH_HEADER_BYTES + 1])]

    imap = Mock()
    imap.uid.side_effect = fetch
    adapter._mark_uid_consumed = Mock()
    gate = Mock(side_effect=lambda data: data["sender_authenticated"])
    assert adapter._preauthorize_uid(imap, b"1", gate) is accepted
    assert imap.uid.call_count == expected_fetches
    assert gate.call_count == (0 if mode in ("oversize", "missing", "empty", "blank", "transient", "first_refused") else 1)
    assert adapter._mark_uid_consumed.called is consumed
    assert (b"1" in adapter._seen_uids) == (mode == "oversize")
    retry = mode in ("empty", "blank", "missing", "transient", "first_refused")
    assert adapter._unfetched == ({1} if retry else set())
    if retry:
        mode = "adjacent"
        assert adapter._preauthorize_uid(imap, b"1", gate)
        gate.assert_called_once()
        adapter._mark_uid_consumed.assert_not_called()


@pytest.mark.parametrize(("host", "accepted"), [
    ("relay-1.mail.test", True), ("RELAY-230.mail.test", True), ("relay-256.mail.test", True),
    ("relay-257.mail.test", False), ("relay-02.mail.test", False), ("relay-x.mail.test", False),
])
def test_bounded_relay_pool(deliver, host, accepted):
    assert deliver(f"{host}; dmarc=pass", authserv_id=[{"range": "relay-{1..256}.mail.test"}])[0] is accepted


@pytest.mark.parametrize("pool", ["mx{1..50000}", "mx{3..1}", "*", "mx{01..6}", "mx{1..06}", "mx{000..01}", "relay-{n}", "{1..4}"])
def test_invalid_pool_does_not_enable_partial_configuration(deliver, pool):
    assert not deliver("mx.test; dmarc=pass", authserv_id=["mx.test", {"range": pool}])[0]


@pytest.mark.parametrize("host", ["stl-mx-02", "stl-mx-03", "stl-mx-10"])
def test_rotating_zero_padded_receivers(deliver, host):
    pool = [{"range": "stl-mx-{02..10}.example.net"}]
    fields = tuple(f"{host}.example.net; {v}" for v in (
        "x-csa=none", "x-me-sender=none", "spf=none", "dkim=pass header.d=example.com",
    ))
    ok, reason = deliver(*fields, authserv_id=pool)
    assert not ok and "split_authserv_ids" in reason and host not in reason
    assert deliver(*fields, authserv_id=pool, split_authserv_ids=pool)[0]
    for unexpected in ("2", "002", "01", "11"):
        assert not deliver(f"stl-mx-{unexpected}.example.net; dmarc=pass", authserv_id=pool)[0]


def test_wholly_encoded_receiver_stamp_requires_explicit_opt_in(deliver):
    # Post.lu (#133811). Adjacent encoded words concatenate without folding whitespace.
    q = "=?utf-8?Q?mx.test=3B_spf=3Dpass_?=\r\n =?utf-8?Q?smtp.mail=3Duser=40example.com?="
    b = "=?US-ASCII?B?" + b64encode(b"mx.test; dkim=pass header.i=@example.com").decode() + "?="
    for field in (q, b):
        assert not deliver(field)[0]
        assert not deliver(field, allow_encoded_auth_results="false")[0]
        assert deliver(field, allow_encoded_auth_results=True)[0]
        assert not deliver(field, authserv_id="other.test", allow_encoded_auth_results=True)[0]


def test_encodings_and_multiple_relays_compose_without_combining_fields(deliver):
    policy = {"authserv_id": ["backup.test", "mx.test"], "allow_encoded_auth_results": True}
    field = "=?UTF-8?Q?backup.test=3B_dkim=3Dpass_header.i=3D=40example.com?="
    assert deliver(field, **policy)[0]
    assert not deliver("mx.test; dkim=none", field, **policy)[0]
    assert not deliver(field, authserv_id="mx.test", allow_encoded_auth_results=True)[0]


@pytest.mark.parametrize("field", [
    "mx.test; =?utf-8?Q?dmarc=3Dpass?=",
    "=?utf-8?Q?mx.test=3B_?= dmarc=pass",
    "=?utf-8?B?%%%?=",
    "=?utf-8?Q?mx.test=3B_dmarc=3Dpass=0A?=",
    "=?utf-8?Q?mx.test=3B_dmarc=3Dpass=XY?=",
    "=?unknown?Q?mx.test=3B_dmarc=3Dpass?=",
])
def test_decoding_is_atomic_and_never_retries_a_lower_field(deliver, field):
    assert not deliver(field, "mx.test; dmarc=pass", allow_encoded_auth_results=True)[0]


@pytest.mark.parametrize("selection, expected", [
    (["mx.test"], True), (["other.test"], False), (["mx.test", "unknown.test"], False),
    ("mx.test", False), (False, False), (True, True),
])
def test_encoded_policy_is_scoped_to_the_decoded_receiver(deliver, selection, expected):
    field = "=?UTF-8?Q?mx.test=3B_dkim=3Dpass_header.i=3D=40example.com?="
    policy = dict(authserv_id=["mx.test", "other.test"], allow_encoded_auth_results=selection)
    assert deliver(field, **policy)[0] is expected
    assert deliver("mx.test; dmarc=pass", **policy)[0]


@pytest.mark.parametrize("language", ["en", "zh-Hans"])
def test_documented_receiver_policy_loads(language):
    from pathlib import Path
    from ruamel.yaml import YAML

    guide = Path(__file__).resolve().parents[2] / "apps" / "docs" / "content" / language / "user-guide/messaging/email.md"
    examples = [block.split("```", 1)[0] for block in guide.read_text(encoding="utf-8").split("```yaml")[1:]]
    policy_example, = [block for block in examples if "split_authserv_ids:" in block]
    config = YAML(typ="safe").load(policy_example)["platforms"]["email"]
    adapter = EmailAdapter(PlatformConfig.from_dict(config))
    assert adapter._authserv_id == frozenset(config["authserv_id"])
    assert adapter._receiver_policy.split == frozenset(config["split_authserv_ids"])
    assert adapter._receiver_policy.smtp == frozenset(config["smtp_authserv_ids"])


@pytest.mark.parametrize("entry", [{"range": 42}, {"range": "mx{1..2}", "typo": 1}, {}])
def test_invalid_range_objects_reject_the_list(deliver, entry):
    assert not deliver("mx.test; dmarc=pass", authserv_id=["mx.test", entry])[0]


@pytest.mark.parametrize(("result", "accepted"), [
    ("auth=pass smtp.auth=user@example.com", True),
    ("auth=pass smtp.auth=USER@example.com smtp.mailfrom=user@example.com", True),
    ("auth=pass smtp.mailfrom=user@example.com", False),
    # Mailcow / Rspamd (#103093, comment 8008331719) reports the envelope only.
    ("dkim=none; auth=pass smtp.mailfrom=user@example.com", False),
    ("auth=pass smtp.auth=alias@example.com", False),
    ("auth=pass smtp.auth=user@example.com smtp.mailfrom=alias@example.com", False),
    ("auth=pass smtp.auth=user@example.com smtp.auth=user@example.com", False),
    ("auth=pass smtp.auth=user@example.com; auth=none", False),
    ("auth=pass smtp.auth=user@example.com; spf=none; spf=none", False),
    ("auth=fail smtp.auth=user@example.com", False),
    ("auth=pass smtp.auth=user@example.com; dmarc=fail", False),
    ("auth=pass smtp.auth=user@example.com; spf=fail", False),
    ("dkim=none; spf=none; auth=pass smtp.auth=user@example.com", True),
    ("auth=pass smtp.auth=user@example.com; dkim=pass header.d=other.test", False),
    ("auth=pass smtp.auth=user@example.com; spf=temperror", False),
])
def test_receiver_reported_submission_identity(deliver, result, accepted):
    assert not deliver("mx.test; " + result)[0]
    policy = {"authserv_id": "mx.test,other.test", "smtp_authserv_ids": ["mx.test"]}
    assert deliver("mx.test; " + result, **policy)[0] is accepted
    assert not deliver("other.test; " + result, **policy)[0]


@pytest.mark.parametrize("sender, accepted", [
    ("Kate@EXAMPLE.com", True),
    ("other@example.com", False),
    ("\N{KELVIN SIGN}ate@example.com", False),
])
def test_submission_folds_only_ascii_for_direct_callers(sender, accepted):
    from plugins.platforms.email.sender_auth import ReceiverPolicy, _verify_sender_authentication

    msg = BytesHeaderParser().parsebytes(
        b"Authentication-Results: mx.test; auth=pass smtp.auth=kate@example.com smtp.mailfrom=Kate@example.com\r\n\r\n"
    )
    pins = frozenset({"mx.test"})
    ok, _ = _verify_sender_authentication(msg, sender, authserv_id=pins, policy=ReceiverPolicy(smtp=pins))
    assert ok is accepted


def test_policy_cannot_add_a_receiver_or_enable_itself_on_a_typo(deliver):
    stamp = "mx.test; auth=pass smtp.auth=user@example.com"
    for invalid in (True, "mx.test,*", ["mx.test", "missing.test"], "other.test"):
        assert not deliver(stamp, smtp_authserv_ids=invalid)[0]


@pytest.mark.parametrize("method", ["dkim2=fail", "dmarc=", "spf/1=pass", "dkim", "spf=???"])
def test_submission_requires_unambiguous_domain_state(deliver, method):
    policy = {"smtp_authserv_ids": ["mx.test"], "split_authserv_ids": ["mx.test"]}
    submission = "auth=pass smtp.auth=user@example.com"
    for clauses in ((method, submission), (submission, method)):
        assert not deliver("mx.test; " + "; ".join(clauses), **policy)[0]
        assert not deliver(*(f"mx.test; {clause}" for clause in clauses), **policy)[0]
    assert deliver(f"mx.test; {method}; dkim=pass header.d=example.com", **policy)[0]


def test_relay_and_submission_capabilities_are_independent(deliver):
    config = {
        "authserv_id": ["relay-2.example.net", "submit.example.net"],
        "split_authserv_ids": ["relay-2.example.net"],
        "smtp_authserv_ids": ["submit.example.net"],
    }
    for receiver in ("relay-2.example.net", "submit.example.net"):
        stamp = f"{receiver}; auth=pass smtp.auth=user@example.com"
        assert deliver(stamp, **config)[0] == (receiver == "submit.example.net")
        block = (f"{receiver}; spf=none", f"{receiver}; dkim=pass header.d=example.com")
        assert deliver(*block, **config)[0] == (receiver == "relay-2.example.net")
    fields = ("relay-2.example.net; auth=fail", "relay-2.example.net; dmarc=pass")
    assert deliver(*fields, **config)[0]
    assert not deliver(*fields, **{**config, "smtp_authserv_ids": ["relay-2.example.net"]})[0]
