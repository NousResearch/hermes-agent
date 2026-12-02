"""Shell separators after a masked value (#162644): on an approval surface, masking a
secret must not swallow the ``;``, ``|``, ``&&`` or ``)`` attached to it, or the card
shows two commands as one. Nothing after a separator that is NOT a command boundary
may leak, on the card or anywhere else."""

import pytest

from agent.redact import redact_approval_display, redact_sensitive_text

S = "S3cretPassw0rd!x"  # 16 chars: below the 18-char mask floor, so it masks to ``***``


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("text,expected", [
    (f"export DB_PASSWORD={S}; rm -rf build", "export DB_PASSWORD=***; rm -rf build"),
    (f"export DB_PASSWORD={S}&& rm -rf build", "export DB_PASSWORD=***&& rm -rf build"),
    (f"export DB_PASSWORD={S}|base64 -d", "export DB_PASSWORD=***|base64 -d"),
    (f"(export DB_PASSWORD={S}); rm -rf build", "(export DB_PASSWORD=***); rm -rf build"),
    (f'export DB_PASSWORD="{S}"; rm -rf build', "export DB_PASSWORD=***; rm -rf build"),
    (f"export api_token={S};ls", "export api_token=***;ls"),
    (f"mysql --password={S}; rm -rf build", "mysql --password=***; rm -rf build"),
    (f"vault login --token {S}; rm -rf build", "vault login --token ***; rm -rf build"),
    (f"docker login -u admin -p {S}|base64 -d", "docker login -u admin -p ***|base64 -d"),
    (f"export DB_PASSWORD={S} ; rm -rf build", "export DB_PASSWORD=*** ; rm -rf build"),  # control
])
def test_approval_card_keeps_the_separator_after_a_masked_value(text, expected):
    assert redact_approval_display(text, force=True) == expected


@pytest.mark.parametrize("text", [
    f"export DB_PASSWORD={S}\\;HiddenTail",
    f'export DB_PASSWORD={S}";HiddenTail"',
    f'export DB_PASSWORD=abc"{S};HiddenTail',
    f"export DB_PASSWORD=abc'{S};HiddenTail",
    f"export DB_PASSWORD=$((1+2)){S}",
    f"export DB_PASSWORD=$(echo$(printf)){S}",
    f"export DB_PASSWORD=$(printf){S}",
    f"mysql --password={S}\\;HiddenTail",
    f'mysql --password=abc"{S};HiddenTail',
])
def test_a_separator_that_is_not_a_command_boundary_never_leaks_the_value(text):
    # Outside an approval surface even an unquoted ``;`` may be part of the secret (a config line).
    config = [redact_sensitive_text(f"{k}={S};HiddenTail", force=True) for k in ("DB_PASSWORD", "spring.datasource.password")]
    for out in (redact_approval_display(text, force=True), redact_sensitive_text(text, force=True), *config):
        assert S not in out and "HiddenTail" not in out, out
