"""A pre-signed AWS link survives redaction whole; the same key ID anywhere else is masked."""

import json

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output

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
        assert redact_sensitive_text(text, force=True) == text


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
    for out in (redact_terminal_output(text, "python dump.py"), redact_sensitive_text(text, force=True)):
        assert KEY not in out.replace(link, "")
        assert (link in out) == (link in text)
