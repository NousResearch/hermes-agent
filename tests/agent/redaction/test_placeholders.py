"""Every mask the redactor puts in front of the model is recognized when it comes back (#30962)."""

import pytest

from agent.redact import (
    clear_vault_redaction_values,
    redact_sensitive_text,
    register_vault_redaction_value,
)
from agent.redact_secret_sources import REDACTED_SECRET_SOURCE_VALUE
from agent.redaction.placeholders import find_redaction_placeholder, placeholder_refusal

JWT = ("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0."
       "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U")
PEM = ("-----BEGIN RSA PRIVATE KEY-----\n"
       "MIIEpAIBAAKCAQEA7fake+material/1234567890abcdefghijklmnopqrstuv\n"
       "-----END RSA PRIVATE KEY-----\n")


# Real redactor output rather than typed-in masks: a format change in the redactor fails here.
@pytest.mark.parametrize("raw, secret, options", [
    ("api_key: sk-proj-abcdefghijklmnopqrstuvwxyz123456\n", "abcdefghijklmnopqrstuvwxyz", {"file_read": True}),
    ("using sk-proj-abcdefghijklmnopqrstuvwxyz123456 now\n", "abcdefghijklmnopqrstuvwxyz", {}),
    ("password: q8Zr2mWx7Lk4Tn9Vb3Hc\n", "q8Zr2mWx7Lk4Tn9Vb3Hc", {}),
    ("Authorization: Bearer q8Zr2mWx7Lk4Tn9Vb3Hc\n", "q8Zr2mWx7Lk4Tn9Vb3Hc", {"file_read": True}),
    ("url = https://q8Zr2mWx7Lk4Tn9Vb3Hc@github.com/a/b\n", "q8Zr2mWx7Lk4Tn9Vb3Hc", {"file_read": True}),
    ("DB_PASSWORD=q8Zr2mWx7Lk4Tn9Vb3Hc\n", "q8Zr2mWx7Lk4Tn9Vb3Hc", {"file_read": True, "secret_file": True}),
    ("DATABASE_URL=postgres://svc:hunter2secret@db.internal/prod\n", "hunter2secret", {"file_read": True}),
    (f"id_token: {JWT}\n", JWT, {"file_read": True}),
    (PEM, "fake+material", {"file_read": True}),
], ids=["prefix-file-read", "prefix-output", "opaque-output", "bearer", "url-token",
        "opaque-secret-file", "connection-string", "jwt", "pem"])
def test_redactor_output_is_recognized(raw, secret, options):
    masked = redact_sensitive_text(raw, force=True, **options)
    assert secret not in masked
    assert find_redaction_placeholder(raw) is None
    assert find_redaction_placeholder(masked) is not None


def test_vault_value_is_recognized_and_the_hint_does_not_offer_the_flag():
    register_vault_redaction_value("correct-horse-battery-staple")
    try:
        masked = redact_sensitive_text("note correct-horse-battery-staple\n")
    finally:
        clear_vault_redaction_values()
    assert "ask the user" in placeholder_refusal("content", masked)
    assert "restart Hermes" not in placeholder_refusal("content", masked)


def test_secret_source_marker_is_recognized_and_the_hint_does_not_offer_the_flag():
    refusal = placeholder_refusal("content", f"value {REDACTED_SECRET_SOURCE_VALUE}\n")
    assert REDACTED_SECRET_SOURCE_VALUE in refusal
    assert "restart Hermes" not in refusal


@pytest.mark.parametrize("text", [
    None,
    "",
    "OPENAI_API_KEY=***",
    '"apiKey": "***"',
    "This is ***important*** text",
    "def foo(...): ...",
    "see foo/bar.../baz.py for details",
    "The password section is important...",
    "Il a dit «bonjour» hier.",
    "postgres://user:realpassword@host/db",
])
def test_ordinary_text_is_not_a_placeholder(text):
    assert find_redaction_placeholder(text) is None
