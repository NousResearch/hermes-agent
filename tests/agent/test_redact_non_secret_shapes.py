"""Non-secret shapes the redactor must leave byte-identical (#142574).

Each false positive here rewrote content an agent then copied back into files; the
positive controls pin that the narrowed rules still mask real credentials.
"""

import pytest

from agent.redact import redact_sensitive_text


@pytest.mark.parametrize("text", [
    "redact_secrets: true",
    "  redact_secrets: false",
    "api_key: null",
    "REDACT_SECRETS=False",
    '"token": "none"',
])
def test_config_literal_under_secret_named_key_is_kept(text):
    assert redact_sensitive_text(text, force=True) == text


def test_opaque_value_under_secret_named_key_still_masked():
    value = "Zq8" + "vN3pL6xR2tY9wB4m"
    out = redact_sensitive_text(f"redact_secrets: {value}", force=True)
    assert value not in out


@pytest.mark.parametrize("text", [
    "python-3.14.7+" + "20260901-linux-x64",
    "torch==2.5.1+" + "20260901.cu124",
    "2.0.0-rc+" + "20260901123045",
])
def test_version_local_segment_is_not_a_phone(text):
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("text", ["call +" + "4915123456789 now", "tel:+" + "4915123456789", "(+" + "15551234567)",
                                  "\u7535\u8bdd+" + "8613812345678", "\u0422\u0435\u043b\u0435\u0444\u043e\u043d+" + "79161234567",
                                  "\u00e9+" + "4915123456789"])
def test_phone_number_still_masked(text):
    assert "****" in redact_sensitive_text(text, force=True)


@pytest.mark.parametrize("text", [
    '    "authorization: bearer ",',
    '    "authorization: bot ",',
    "Authorization: Basic",
    "proxy-authorization: token",
    "Send the `Authorization: Bearer` header.",
    "(Proxy-Authorization: Basic)",
    "Authorization: Token;",
])
def test_bare_authorization_scheme_word_is_kept(text):
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("header", ["Authorization: Bearer ", "Authorization: Bot ", "Authorization: ", "Authorization: token:"])
def test_authorization_credential_still_masked(header):
    credential = "opaque" + "Cred3ntialValue0123456789"
    out = redact_sensitive_text(f'curl -H "{header}{credential}"', force=True)
    assert credential not in out
    assert out.count('"') == 2


@pytest.mark.parametrize("key", ["AUTH_METHOD", "POSTGRES_HOST_AUTH_METHOD"])
def test_auth_method_mapping_and_assignment_forms_agree(key):
    mapping = f"{{'{key}': 'trust'}}"
    assignment = f"{key}=trust"
    assert redact_sensitive_text(mapping, force=True) == mapping
    assert redact_sensitive_text(assignment, force=True) == assignment


@pytest.mark.parametrize("text", [
    "AUTH_METHOD=scram-sha-256",
    "auth_method=md5",
    "POSTGRES_HOST_AUTH_METHOD=ldap",
    "AUTH_METHOD=password",
    'POSTGRES_HOST_AUTH_METHOD="cert"',
    "export POSTGRES_HOST_AUTH_METHOD=trust",
    "  AUTH_METHOD=trust",
    "AUTH_METHOD=trust;",
])
def test_auth_method_assignment_is_kept(text):
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("text", [
    "POSTGRES_PASSWORD=trust",
    "DB_AUTH_METHOD=cert",  # outside the two named keys
    "AUTH_METHOD=trust-me-please",
    "POSTGRES_HOST_AUTH_METHOD=" + "Zq8vN3pL6xR2tY9wB4m",
])
def test_other_assignments_still_masked(text):
    out = redact_sensitive_text(text, force=True)
    assert out != text
    assert "***" in out
