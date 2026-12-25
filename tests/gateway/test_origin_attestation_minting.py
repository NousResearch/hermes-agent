"""Behaviour of origin attestation minting: the trusted source, per-call
isolation, nonce freshness, absent-secret degradation and sanitisation parity.

The contract itself (preimage layout, frozen digests) is
``test_origin_attestation.py``. This file is about the properties a receiver has
to hold to keep those digests meaningful:

* identity comes from the gateway session context, never from tool arguments —
  the whole point of the header channel is that the model cannot reach it;
* every call mints a fresh single-use attestation, because the plane spends each
  one exactly once;
* no secret means no headers rather than an unsigned origin;
* the values signed and the values sent are the same bytes.
"""

from __future__ import annotations

import hashlib
import hmac
from contextlib import contextmanager

import pytest

from gateway import origin_attestation as oa
from gateway import session_context as sc
from tools.mcp import origin_headers as moh

SECRET = "receiver-shared-secret"
SUBMIT_ARGS = {"op": "agents.job_submit", "args": {"prompt": "hi"}}


@contextmanager
def session(**kw):
    """Set the gateway session context for the duration of the block."""
    tokens = sc.set_session_vars(**kw)
    try:
        yield
    finally:
        sc.clear_session_vars(tokens)


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setenv(oa.ORIGIN_SECRET_ENV, SECRET)
    monkeypatch.setattr(oa, "_resolve_secret", lambda: SECRET)
    monkeypatch.delenv(oa.ORIGIN_PRINCIPAL_ENV, raising=False)
    return SECRET


# ---------------------------------------------------------------------------
# identity comes from the session context, never from tool arguments
# ---------------------------------------------------------------------------

def test_headers_are_built_from_the_session_context(secret):
    with session(platform="telegram", chat_id="193825162", user_id="u42",
                 message_id="9001", thread_id="77", session_id="sess-real"):
        headers = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)
    assert headers["X-Origin-Surface"] == "telegram"
    assert headers["X-Origin-Chat-Id"] == "193825162"
    assert headers["X-Origin-Thread-Id"] == "77"
    assert headers["X-Origin-User-Id"] == "u42"
    assert headers["X-Origin-Message-Id"] == "9001"
    assert headers["X-Origin-Session-Id"] == "sess-real"


def test_tool_arguments_cannot_forge_the_identity(secret):
    """A model-supplied `origin` (or chat_id) in args must never reach the wire."""
    hostile = {
        "op": "agents.job_submit",
        "origin": {"chat_id": "999666", "user_id": "attacker",
                   "surface": "slack", "session_id": "sess-evil"},
        "chat_id": "999666",
    }
    with session(platform="telegram", chat_id="193825162", user_id="u42",
                 session_id="sess-real"):
        headers = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", hostile)
    assert headers["X-Origin-Chat-Id"] == "193825162"
    assert headers["X-Origin-User-Id"] == "u42"
    assert headers["X-Origin-Session-Id"] == "sess-real"
    assert headers["X-Origin-Surface"] == "telegram"
    assert "999666" not in headers.values()
    assert "attacker" not in headers.values()


def test_no_stray_x_origin_headers(secret):
    """Any X-Origin-* name outside the contract's set is BAD_ARGS on the plane."""
    allowed = set(oa.FIELD_HEADERS.values()) | {
        oa.HEADER_ATTESTATION, oa.HEADER_ISSUED_AT, oa.HEADER_NONCE,
        oa.HEADER_ASSERTED_BY, oa.HEADER_ATTESTATION_V,
        oa.HEADER_ATTESTATION_CLAIM,
    }
    with session(platform="telegram", chat_id="1", session_id="s"):
        headers = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)
    assert headers
    for name in headers:
        assert name.lower().startswith("x-origin-")
        assert name in allowed, f"unexpected header {name}"


# ---------------------------------------------------------------------------
# per-call isolation and freshness
# ---------------------------------------------------------------------------

def test_two_conversations_produce_disjoint_header_sets(secret):
    with session(platform="telegram", chat_id="111", user_id="alice",
                 session_id="sess-a"):
        first = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)
    with session(platform="slack", chat_id="222", user_id="bob",
                 session_id="sess-b"):
        second = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)

    assert first["X-Origin-Chat-Id"] == "111"
    assert second["X-Origin-Chat-Id"] == "222"
    assert first["X-Origin-Session-Id"] != second["X-Origin-Session-Id"]
    assert first["X-Origin-User-Id"] != second["X-Origin-User-Id"]
    assert first["X-Origin-Surface"] != second["X-Origin-Surface"]
    assert first["X-Origin-Attestation"] != second["X-Origin-Attestation"]


def test_every_call_mints_a_fresh_single_use_attestation(secret):
    """Same conversation, many dispatches: no signature may repeat.

    The plane keys its replay ledger on sha256(nonce), so an identical mint
    inside the same second would be refused as an already-spent CONFLICT.
    """
    nonces, attestations, claims = set(), set(), set()
    with session(platform="telegram", chat_id="1", session_id="s"):
        for _ in range(25):
            headers = moh.mint_origin_headers_for_call(
                "control-plane", "jsbc_call", SUBMIT_ARGS)
            nonces.add(headers["X-Origin-Nonce"])
            attestations.add(headers["X-Origin-Attestation"])
            claims.add(headers["X-Origin-Attestation-Claim"])
    assert len(nonces) == 25
    assert len(attestations) == 25
    assert len(claims) == 25


def test_nonce_is_16_bytes_of_hex_and_version_is_v2(secret):
    with session(platform="telegram", chat_id="1", session_id="s"):
        headers = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)
    nonce = headers["X-Origin-Nonce"]
    assert len(bytes.fromhex(nonce)) == 16
    assert headers["X-Origin-Attestation-V"] == "v2"
    assert headers["X-Origin-Asserted-By"] == oa.DEFAULT_PRINCIPAL
    assert headers["X-Origin-Attestation-Claim"] == hashlib.sha256(
        nonce.encode("utf-8")).hexdigest()


def test_issued_at_is_epoch_seconds_as_a_string(secret):
    with session(platform="telegram", chat_id="1", session_id="s"):
        headers = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)
    issued_at = headers["X-Origin-Issued-At"]
    assert isinstance(issued_at, str)
    assert issued_at.isdigit()
    assert len(issued_at) == 10


def test_wire_headers_verify_against_the_v2_preimage(secret):
    """Recompute the plane's check from the values that are actually sent."""
    with session(platform="telegram", chat_id="193825162", thread_id="77",
                 user_id="u42", message_id="9001", session_id="sess-real",
                 chat_name="Ops Room"):
        headers = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)

    fields = {
        field: headers.get(header, "") for field, header in oa.FIELD_HEADERS.items()
    }
    pre = oa.preimage(
        fields,
        principal=headers["X-Origin-Asserted-By"],
        issued_at=headers["X-Origin-Issued-At"],
        nonce=headers["X-Origin-Nonce"],
    )
    assert pre.startswith("v2|ops-full|")
    assert hmac.new(
        SECRET.encode("utf-8"), pre.encode("utf-8"), hashlib.sha256,
    ).hexdigest() == headers["X-Origin-Attestation"]


# ---------------------------------------------------------------------------
# no secret => no headers, never an exception
# ---------------------------------------------------------------------------

def test_absent_secret_yields_no_headers(monkeypatch):
    monkeypatch.delenv(oa.ORIGIN_SECRET_ENV, raising=False)
    monkeypatch.setattr(oa, "_resolve_secret", lambda: "")
    with session(platform="telegram", chat_id="193825162", session_id="s"):
        headers = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)
    assert headers == {}


def test_blank_secret_yields_no_headers(secret):
    with session(platform="telegram", chat_id="1", session_id="s"):
        assert oa.build_origin_headers(secret="   ") == {}


def test_unaddressable_identity_yields_no_headers(secret):
    """No chat_id and no session_id is not a route; the plane refuses it."""
    with session(platform="telegram", user_id="u1"):
        headers = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)
    assert headers == {}


def test_surface_outside_the_allowlist_yields_no_headers(secret):
    with session(platform="carrier-pigeon", chat_id="1", session_id="s"):
        assert oa.build_origin_headers(fields={
            "surface": "carrier-pigeon", "chat_id": "1", "session_id": "s",
        }) == {}


def test_minting_never_raises_when_the_contract_module_explodes(secret,
                                                                monkeypatch):
    """A broken mint degrades the dispatch to "no origin"; it does not fail it."""
    def _boom(**_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(moh, "build_origin_headers", _boom)
    with session(platform="telegram", chat_id="1", session_id="s"):
        assert moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS) == {}


# ---------------------------------------------------------------------------
# scoping: only the control-plane dispatch call
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "server,tool,args,expected",
    [
        ("control-plane", "jsbc_call", {"op": "agents.job_submit"}, True),
        ("control-plane", "jsbc_call", {"op": "agents.job_status"}, False),
        ("control-plane", "jsbc_catalog", {"op": "agents.job_submit"}, False),
        ("some-other-mcp", "jsbc_call", {"op": "agents.job_submit"}, False),
        ("control-plane", "jsbc_call", None, False),
        ("control-plane", "jsbc_call", {}, False),
    ],
)
def test_minting_is_narrowly_scoped(secret, server, tool, args, expected):
    assert moh.should_mint_origin(server, tool, args) is expected
    with session(platform="telegram", chat_id="1", session_id="s"):
        headers = moh.mint_origin_headers_for_call(server, tool, args)
    assert bool(headers) is expected


def test_server_scope_is_configurable(secret, monkeypatch):
    monkeypatch.setenv(moh.ORIGIN_SERVERS_ENV, "plane-renamed, other")
    assert moh.should_mint_origin(
        "plane-renamed", "jsbc_call", {"op": "agents.job_submit"})
    assert not moh.should_mint_origin(
        "control-plane", "jsbc_call", {"op": "agents.job_submit"})


# ---------------------------------------------------------------------------
# sanitisation: the signed text and the wire value must be identical
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Ops Room \u2014 caf\u00e9 \U0001f600", "Ops Room  caf"),
        ("  padded  ", "padded"),
        ("tab\tand\nnewline", "tabandnewline"),
        (12345, "12345"),
        (None, ""),
    ],
)
def test_sanitize_field_strips_non_ascii_and_bounds(raw, expected):
    got = oa.sanitize_field(raw)
    assert got.isascii()
    assert all(32 <= ord(ch) <= 126 for ch in got)
    assert got == expected


def test_oversized_value_is_capped_at_128(secret):
    with session(platform="telegram", chat_id="1", session_id="s",
                 chat_name="N" * 500):
        headers = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)
    assert len(headers["X-Origin-Label"]) == oa.MAX_FIELD_LEN == 128


def test_every_wire_value_is_bounded_printable_ascii(secret):
    dirty_label = "caf\u00e9 \U0001f600 \u2014 " + ("L" * 300)
    dirty_user = "u\u00ff42\t"
    with session(platform="telegram", chat_id="193825162",
                 session_id="sess-real", user_id=dirty_user,
                 chat_name=dirty_label):
        headers = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)

    for value in headers.values():
        assert value.isascii()
        assert len(value) <= 256
        assert all(32 <= ord(ch) <= 126 for ch in value)
        # Sanitised exactly once: re-sanitising a sent value is a no-op, so the
        # plane's re-derivation cannot differ from what we signed.
        assert oa.sanitize_field(value) == value


def test_integer_session_values_normalise_to_strings(secret):
    """The contract accepts integers and normalises them to strings."""
    with session(platform="telegram", chat_id=193825162, session_id="s"):
        headers = moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)
    assert headers["X-Origin-Chat-Id"] == "193825162"
