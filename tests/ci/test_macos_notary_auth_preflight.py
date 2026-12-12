"""Pre-build macOS notarization credential preflight tests."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
import pytest

# The workflow-step pins here replayed .github/workflows steps; they were deleted
# with GitHub Actions (card t_f19ab9cf). The preflight module itself stays pinned.

_PEM_BEGIN = "-----BEGIN " + "PRIVATE KEY-----"
_PEM_END = "-----END " + "PRIVATE KEY-----"


def _der(tag: int, content: bytes) -> bytes:
    if len(content) < 0x80:
        return bytes([tag, len(content)]) + content
    return bytes([tag, 0x81, len(content)]) + content


def _pem(der: bytes, *, newline: str = "\n") -> str:
    body = base64.b64encode(der).decode("ascii")
    return newline.join([_PEM_BEGIN, *(body[i : i + 64] for i in range(0, len(body), 64)), _PEM_END, ""])


def _synthetic_p8(*, newline: str = "\n") -> str:
    """Build a PKCS#8 P-256 key laid out like App Store Connect's .p8 files (not a usable key)."""
    p256 = _der(0x06, bytes.fromhex("2a8648ce3d030107"))
    algorithm = _der(0x30, _der(0x06, bytes.fromhex("2a8648ce3d0201")) + p256)
    public = _der(0xA1, _der(0x03, b"\x00\x04" + b"\x22" * 64))
    ec_key = _der(0x30, _der(0x02, b"\x01") + _der(0x04, b"\x11" * 32) + _der(0xA0, p256) + public)
    return _pem(_der(0x30, _der(0x02, b"\x00") + algorithm + _der(0x04, ec_key)), newline=newline)


def test_validate_p8_pem_accepts_pkcs8_and_rejects_malformed_keys():
    from scripts.ci.check_macos_notary_auth import validate_p8_pem

    def pkcs8(key) -> str:
        return key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
        ).decode("ascii")

    assert validate_p8_pem(pkcs8(ec.generate_private_key(ec.SECP256R1()))) is None
    assert validate_p8_pem(_synthetic_p8()) is None
    assert validate_p8_pem(_synthetic_p8(newline="\r\n")) is None

    # A lost body line still decodes as base64 and still starts with the SEQUENCE tag.
    lost_line = _synthetic_p8().splitlines()
    del lost_line[2]
    # Each envelope below breaks one rule of an otherwise well-formed P-256 PrivateKeyInfo.
    p256 = _der(0x30, bytes.fromhex("06072a8648ce3d0201 06082a8648ce3d030107"))
    fields = _der(0x02, b"\x00") + p256 + _der(0x04, b"\x00")
    for bad in (
        _pem(b"\x30"),  # SEQUENCE tag without its length byte
        "\n".join(lost_line),
        # The wrong key in the secret: well-formed PKCS#8, but RSA (a Developer ID key, say) or P-384.
        pkcs8(rsa.generate_private_key(public_exponent=65537, key_size=2048)),
        pkcs8(ec.generate_private_key(ec.SECP384R1())),
        _pem(_der(0x30, _der(0x02, b"\x00") + _der(0x30, b"") + _der(0x04, b"\x00"))),
        _pem(_der(0x30, _der(0x02, b"\x00") + p256 + _der(0x02, b"\x00"))),
        _pem(_der(0x31, fields)),
        _pem(_der(0x30, fields) + b"\x00"),
        _pem(_der(0x30, fields[:-2] + b"\x02\x00")),
        "",
        "   \n\t ",
        "not-a-pem-key",
        f"{_PEM_BEGIN}\n{_PEM_END}\n",
        f"{_PEM_END}\nabcd\n{_PEM_BEGIN}\n",
        f"-----BEGIN ENCRYPTED PRIVATE KEY-----\n{base64.b64encode(b'0' * 40).decode()}\n-----END ENCRYPTED PRIVATE KEY-----\n",
        f"{_PEM_BEGIN}\n%%%not-valid-base64%%%\n{_PEM_END}\n",
        f"{_PEM_BEGIN}\n{base64.b64encode(b'not-der-sequence-payload-at-all-1234567890').decode()}\n{_PEM_END}\n",
    ):
        assert validate_p8_pem(bad) is not None, f"expected rejection for {bad!r}"


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (
            "Error: HTTP status code: 401. Unauthenticated. Ensure that all authentication arguments are correct.",
            "auth_failed",
        ),
        (
            "Error: HTTP status code: 401. Invalid credentials. Username or password is incorrect.",
            "auth_failed",
        ),
        (
            "Error: HTTP status code: 403.\n"
            "A required agreement is missing or has expired.\n"
            "Ensure your team has signed the necessary legal agreements and that they are not expired.",
            "auth_failed",
        ),
        ("Error: HTTP status code: 403. Forbidden.", "auth_failed"),
        ("Error: HTTPError(statusCode: Optional(401), error: unauthorized)", "auth_failed"),
        ("Error: HTTPError(statusCode: Optional(403), error: forbidden)", "auth_failed"),
        ("Error: The value 'not-a-uuid' is invalid for '--issuer <issuer>'", "auth_failed"),
        ("Error: Invalid option: ***", "auth_failed"),
        ("Error: Failed to parse private key (CryptoKit.CryptoKitError error 1.)", "auth_failed"),
        (
            "Error: HTTP status code: 500.\n"
            "Internal server error.\n"
            "Error communicating with authentication service.\n"
            "Please try again at a later time.",
            "transient",
        ),
        # A 5xx status or a transport failure wins over auth-sounding text in the same output.
        ("Error: HTTP status code: 500. Unauthenticated.", "transient"),
        ("Error: HTTP status code: 502. Bad Gateway.", "transient"),
        ("Error: HTTP status code: 503. Service Unavailable.", "transient"),
        ("Error: HTTP status code: 504. Gateway Timeout.", "transient"),
        ("Error: HTTP status code: 429. Too Many Requests.", "transient"),
        (
            'Error: HTTPError(statusCode: nil, error: Error Domain=NSURLErrorDomain Code=-1001 "The request timed out.")',
            "transient",
        ),
        ('Error Domain=NSURLErrorDomain Code=-1005 "The network connection was lost."', "transient"),
        ('Error Domain=NSURLErrorDomain Code=-1009 "The Internet connection appears to be offline."', "transient"),
        ('Error Domain=NSURLErrorDomain Code=-1005 "The network connection was lost." Invalid credentials.', "transient"),
        ("xcrun: error: unexpected transient portal hiccup", "transient"),
    ],
)
def test_classify_notarytool_failure_distinguishes_auth_from_transient(output: str, expected: str):
    from scripts.ci.check_macos_notary_auth import PreflightStatus, classify_notarytool_failure

    status, reason = classify_notarytool_failure(output)
    assert status is PreflightStatus(expected), (output, status, reason)
    assert reason


def test_check_notary_auth_handles_success_timeout_oserror_and_redacts_secrets(tmp_path: Path):
    from scripts.ci.check_macos_notary_auth import PreflightStatus, check_notary_auth

    key_file = tmp_path / "apple-api-key.p8"
    pem = _synthetic_p8()
    key_file.write_text(pem, encoding="utf-8")
    key_id = "FAKEKEY999"
    issuer = "11111111-2222-3333-4444-555555555555"
    seen_calls: list[tuple[list[str], float]] = []

    def ok_runner(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        seen_calls.append((argv, timeout))
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout=json.dumps({"history": [{"id": "a"}, {"id": "b"}], "message": "ok"}),
            stderr="",
        )

    ok = check_notary_auth(str(key_file), key_id, issuer, timeout=12.0, runner=ok_runner)
    assert ok.status is PreflightStatus.OK
    assert "2" in ok.message
    assert seen_calls == [
        (
            [
                "xcrun",
                "notarytool",
                "history",
                "--key",
                str(key_file),
                "--key-id",
                key_id,
                "--issuer",
                issuer,
                "--output-format",
                "json",
            ],
            12.0,
        )
    ]

    def leaking_401_runner(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv,
            1,
            stdout="",
            stderr=f"Error: HTTP status code: 401. Unauthenticated. key-id={key_id} issuer={issuer}\n{pem}",
        )

    failed = check_notary_auth(str(key_file), key_id, issuer, runner=leaking_401_runner)
    assert failed.status is PreflightStatus.AUTH_FAILED
    combined = f"{failed.message}\n{failed.detail}"
    assert key_id not in combined
    assert issuer not in combined
    assert _PEM_BEGIN not in combined

    # Key material echoed without markers, wrapped at other columns than the file's, on either log path.
    body = "".join(pem.splitlines()[1:-1])
    rewrapped = [body[i : i + 40] for i in range(0, len(body), 40)]
    for code, expected in ((401, PreflightStatus.AUTH_FAILED), (500, PreflightStatus.TRANSIENT)):
        for stream in ("stdout", "stderr"):
            def body_echo_runner(
                argv: list[str], timeout: float, code: int = code, stream: str = stream,
            ) -> subprocess.CompletedProcess[str]:
                output = f"Error: HTTP status code: {code}.\nkey:\n" + "\n".join(rewrapped)
                return subprocess.CompletedProcess(
                    argv, 1, stdout=output if stream == "stdout" else "", stderr=output if stream == "stderr" else "",
                )

            echoed = check_notary_auth(str(key_file), key_id, issuer, runner=body_echo_runner)
            assert echoed.status is expected
            leaked = [chunk for chunk in rewrapped if chunk in f"{echoed.message}\n{echoed.detail}"]
            assert not leaked, f"key material from {stream} reached the log on HTTP {code}"

    # The verdict comes from notarytool's text alone; nothing in the key file can rewrite it.
    preamble_key = tmp_path / "preamble.p8"
    preamble_key.write_text("403\n" + pem, encoding="utf-8")

    def forbidden_runner(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="Error: HTTP status code: 403. Forbidden.")

    forbidden = check_notary_auth(str(preamble_key), key_id, issuer, runner=forbidden_runner)
    assert forbidden.status is PreflightStatus.AUTH_FAILED

    def timeout_runner(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(argv, timeout)

    timed_out = check_notary_auth(str(key_file), key_id, issuer, timeout=5.0, runner=timeout_runner)
    assert timed_out.status is PreflightStatus.TRANSIENT

    def missing_tool_runner(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("xcrun not found")

    missing_tool = check_notary_auth(str(key_file), key_id, issuer, runner=missing_tool_runner)
    assert missing_tool.status is PreflightStatus.TRANSIENT

    bad_key = tmp_path / "bad.p8"
    bad_key.write_text("not a pem", encoding="utf-8")
    called = False

    def must_not_run(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        nonlocal called
        called = True
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    bad = check_notary_auth(str(bad_key), key_id, issuer, runner=must_not_run)
    assert bad.status is PreflightStatus.AUTH_FAILED
    assert not called

    absent = check_notary_auth(str(tmp_path / "missing.p8"), key_id, issuer, runner=must_not_run)
    assert absent.status is PreflightStatus.AUTH_FAILED
    assert not called

