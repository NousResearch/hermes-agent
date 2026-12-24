"""The origin attestation wire contract, pinned to its published test vectors.

Every literal here is copied byte for byte from the "Test vectors" section of
``docs/origin-attestation.md`` in JSBCPartners/control-plane. They are the
plane's own frozen preimages and digests: if Hermes-side minting drifts by one
byte, every submit stops verifying and the job's result becomes an unroutable
isolated wake in a fresh session instead of an answer in the conversation that
asked. These tests are the regression net for that.

The vectors use secret ``receiver-shared-secret``, principal ``ops-full``,
``issued_at`` ``1787900000``, fields
``{surface: telegram, chat_id: 193825162, session_id: s-abc, user_id: u1}``
(``thread_id``, ``message_id`` and ``label`` absent — empty slots), and, for v2,
``nonce = 6f1d9c2b8a4e7f30``.
"""

from __future__ import annotations

import hashlib
import hmac

import pytest

from gateway import origin_attestation as oa

SECRET = "receiver-shared-secret"
PRINCIPAL = "ops-full"
ISSUED_AT = "1787900000"
NONCE = "6f1d9c2b8a4e7f30"

VECTOR_FIELDS = {
    "surface": "telegram",
    "chat_id": "193825162",
    "session_id": "s-abc",
    "user_id": "u1",
}

V1_PREIMAGE = "v1|ops-full|1787900000|telegram|193825162||s-abc|u1||"
V2_PREIMAGE = (
    "v2|ops-full|1787900000|6f1d9c2b8a4e7f30|telegram|193825162||s-abc|u1||"
)
V1_ATTESTATION = (
    "f21674ae15a626ddd2f07b873170591b726f29b1f2ab80aa24fce57f6fb35fcb"
)
V2_ATTESTATION = (
    "3aec948047831e2d7e4f45cc3c3ffcd32a91730668df747ab52f3f3619428a15"
)
# sha256("6f1d9c2b8a4e7f30") — the v2 claim declaration.
V2_CLAIM = "b05f0e207d87d41e4b565641ace5d6acddec45a21b4d9b1a26cde96d8fa65b0b"


def test_v1_preimage_and_digest_are_frozen():
    pre = oa.preimage(VECTOR_FIELDS, principal=PRINCIPAL, issued_at=ISSUED_AT)
    assert pre == V1_PREIMAGE
    assert oa.attestation_for(
        VECTOR_FIELDS, principal=PRINCIPAL, issued_at=ISSUED_AT, secret=SECRET,
    ) == V1_ATTESTATION


def test_v2_preimage_and_digest_are_frozen():
    pre = oa.preimage(
        VECTOR_FIELDS, principal=PRINCIPAL, issued_at=ISSUED_AT, nonce=NONCE,
    )
    assert pre == V2_PREIMAGE
    assert oa.attestation_for(
        VECTOR_FIELDS,
        principal=PRINCIPAL,
        issued_at=ISSUED_AT,
        secret=SECRET,
        nonce=NONCE,
    ) == V2_ATTESTATION


def test_claim_digest_is_frozen():
    assert oa.attestation_claim(NONCE) == V2_CLAIM


def test_minting_reproduces_the_frozen_v2_vector():
    """The public minting path, not just the HMAC helper, matches the contract."""
    headers = oa.build_origin_headers(
        fields=VECTOR_FIELDS,
        secret=SECRET,
        principal=PRINCIPAL,
        issued_at=int(ISSUED_AT),
        nonce=NONCE,
    )

    assert headers["X-Origin-Attestation"] == V2_ATTESTATION
    assert headers["X-Origin-Attestation-Claim"] == V2_CLAIM
    assert headers["X-Origin-Attestation-V"] == "v2"
    assert headers["X-Origin-Asserted-By"] == PRINCIPAL
    assert headers["X-Origin-Issued-At"] == ISSUED_AT
    assert headers["X-Origin-Nonce"] == NONCE
    assert headers["X-Origin-Surface"] == "telegram"
    assert headers["X-Origin-Chat-Id"] == "193825162"
    assert headers["X-Origin-Session-Id"] == "s-abc"
    assert headers["X-Origin-User-Id"] == "u1"
    # Absent fields get no header at all (the plane's slot stays empty).
    assert "X-Origin-Thread-Id" not in headers
    assert "X-Origin-Message-Id" not in headers
    assert "X-Origin-Label" not in headers
    # And nothing outside the contract's exhaustive header set is emitted: the
    # plane refuses any other X-Origin-* name with BAD_ARGS.
    assert len(headers) == 10


def test_plane_recomputation_of_the_minted_headers_matches():
    """A receiver-side re-derivation from the *sent* values verifies.

    This is what the plane does: it rebuilds the preimage out of the header
    values it received and re-HMACs. Signed text and wire value must therefore
    be byte-identical.
    """
    headers = oa.build_origin_headers(
        fields=VECTOR_FIELDS,
        secret=SECRET,
        principal=PRINCIPAL,
        issued_at=int(ISSUED_AT),
        nonce=NONCE,
    )
    resend_fields = {
        field: headers.get(header, "")
        for field, header in oa.FIELD_HEADERS.items()
    }
    rederived = hmac.new(
        SECRET.encode("utf-8"),
        oa.preimage(
            resend_fields,
            principal=headers["X-Origin-Asserted-By"],
            issued_at=headers["X-Origin-Issued-At"],
            nonce=headers["X-Origin-Nonce"],
        ).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    assert rederived == headers["X-Origin-Attestation"] == V2_ATTESTATION


def test_rederivation_from_headers_is_exact_not_merely_equivalent():
    """Losing the fixed-arity slot layout would still HMAC "fine" — but wrong."""
    headers = oa.build_origin_headers(
        fields=VECTOR_FIELDS,
        secret=SECRET,
        principal=PRINCIPAL,
        issued_at=int(ISSUED_AT),
        nonce=NONCE,
    )
    pre = oa.preimage(
        {field: headers.get(header, "") for field, header in oa.FIELD_HEADERS.items()},
        principal=headers["X-Origin-Asserted-By"],
        issued_at=headers["X-Origin-Issued-At"],
        nonce=headers["X-Origin-Nonce"],
    )
    assert pre == V2_PREIMAGE
    # Every routing field has a slot even when it is empty.
    assert pre.split("|") == [
        "v2", "ops-full", "1787900000", "6f1d9c2b8a4e7f30",
        "telegram", "193825162", "", "s-abc", "u1", "", "",
    ]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda h: h.update({"X-Origin-Chat-Id": "193825163"}),
        lambda h: h.update({"X-Origin-Session-Id": "s-abd"}),
        lambda h: h.update({"X-Origin-Surface": "slack"}),
        lambda h: h.update({"X-Origin-Asserted-By": "ops-readonly"}),
        lambda h: h.update({"X-Origin-Nonce": "6f1d9c2b8a4e7f31"}),
        lambda h: h.update({"X-Origin-Issued-At": "1787900001"}),
    ],
)
def test_tampering_any_bound_slot_breaks_the_signature(mutator):
    """Audience, expiry, per-call nonce and every routing field are signed."""
    headers = oa.build_origin_headers(
        fields=VECTOR_FIELDS,
        secret=SECRET,
        principal=PRINCIPAL,
        issued_at=int(ISSUED_AT),
        nonce=NONCE,
    )
    mutator(headers)
    rederived = oa.attestation_for(
        {field: headers.get(header, "") for field, header in oa.FIELD_HEADERS.items()},
        principal=headers["X-Origin-Asserted-By"],
        issued_at=headers["X-Origin-Issued-At"],
        secret=SECRET,
        nonce=headers["X-Origin-Nonce"],
    )
    assert rederived != headers["X-Origin-Attestation"]
