"""A pre-signed AWS link survives redaction whole; the same key ID anywhere else is masked."""

import json

import pytest

from agent import outbound_files, redact_secret_sources
from agent.redact import redact_code_output, redact_for_egress, redact_sensitive_text, redact_terminal_output
from agent.redact_phone_policy import redact_assistant_reply, redact_for_chat_egress
from gateway import session_prompt_history
from hermes_cli import profiles_export_scrub

KEY = "AK" + "IA" + "IOSFODNN7EXAMPLE"
SCOPE = "/20261228/us-east-1/s3/aws4_request"


def _link(scope: str) -> str:
    return (f"https://b.s3.amazonaws.com/k?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential={KEY}{scope}"
            "&X-Amz-Expires=900&X-Amz-Signature=" + "5d" * 32)


@pytest.fixture(autouse=True)
def _redaction_on(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("scope", [SCOPE, SCOPE.replace("/", "%2F"), SCOPE.replace("/", "%2f")])
def test_presigned_link_is_unchanged(scope):
    link = _link(scope)
    for text in (link, f"done\n{link}\n\x1b[32m{link}\x1b[0m\n", json.dumps({"upload_url": link}),
                 json.dumps({"upload_url": link}).replace("&", "\\u0026")):
        assert redact_terminal_output(text, "aws s3 presign s3://b/k") == text
        for shown in (redact_code_output, redact_assistant_reply, redact_for_chat_egress):
            assert shown(text) == text


@pytest.mark.parametrize("text", [
    f"headers={{'Authorization': b'AWS4-HMAC-SHA256 Credential={KEY}{SCOPE}, SignedHeaders=host'}}",
    f"Authorization: AWS4-HMAC-SHA256 Credential={KEY}{SCOPE}, SignedHeaders=host",
    f'{{"X-Amz-Credential": "{KEY}{SCOPE}"}}',
    f"X-Amz-Credential={KEY}{SCOPE}",
    f"https://b.s3.amazonaws.com/{KEY}{SCOPE}?key={KEY}{SCOPE}",
    f"{_link(SCOPE)} AWS_ACCESS_KEY_ID={KEY}",
])
def test_key_id_outside_the_link_parameter_is_masked(text):
    link = _link(SCOPE)
    for out in (redact_terminal_output(text, "python dump.py"), redact_for_chat_egress(text)):
        assert KEY not in out.replace(link, "")
        assert (link in out) == (link in text)


def test_a_check_for_secrets_still_takes_the_link_for_one():
    """The whole link works for whoever holds it, so only text shown to the agent or the user keeps it."""
    link = _link(SCOPE.replace("/", "%2F"))
    assert outbound_files._has_secret(f"see {link}\n".encode())
    assert redact_secret_sources._worth_registering("MODEL_DOWNLOAD_URL", link)
    assert session_prompt_history._carries_credential(link.replace("&", "\\u0026"))
    assert profiles_export_scrub._is_literal_credential("source", link, "grouped")
    assert KEY not in redact_for_egress(link) + redact_sensitive_text(link, force=True)
    assert KEY not in redact_terminal_output(f"DOWNLOAD_LINK={link}", "cat .env")
